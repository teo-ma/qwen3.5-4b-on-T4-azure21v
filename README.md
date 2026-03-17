# Qwen3.5-4B 在 T4 环境的架构与部署说明（独立版）

> 说明：本文档仅总结 T4 部署环境与流程，不包含 A10 相关内容。

## 1. 部署目标

- 云环境：Azure China (21Vianet)
- 区域：China North 3
- 计算规格：`Standard_NC16as_T4_v3`（单卡 Tesla T4）
- 推理模型：`Qwen3.5-4B`
- 推理引擎：`vLLM`
- 对外接口：OpenAI 兼容 API（`/v1/models`、`/v1/chat/completions`）

## 2. 架构概览（T4-only）

```mermaid
flowchart LR
  USER[浏览器用户] -->|HTTPS 443| APP[Azure App Service\nqwen4b-webtest-cn3-0318064255]
  APP -->|HTTP 8000| PIP[公网 IP]
  U[客户端/测试脚本] -->|HTTP 8000| PIP
    PIP --> NSG[NSG 入站规则 TCP/8000]
    NSG --> VM[T4 VM<br/>Standard_NC16as_T4_v3]

    subgraph VMIN[VM 内部]
      SVC[systemd: vllm-qwen4b.service]
      VENV[Python venv<br/>/data/venvs/vllm4b]
      MODEL[本地模型目录<br/>/data/models/Qwen3.5-4B]
      LOG[运行日志<br/>journald + /data/logs]
      GPU[NVIDIA Tesla T4]
    end

    VM --> SVC
    SVC --> VENV
    SVC --> MODEL
    SVC --> GPU
    SVC --> LOG
```

  ## 2.1 Web App 测试客户端配置（App Service）

  - 目的：作为 Qwen3.5-4B 的浏览器测试入口，避免每次手工构造 curl 请求。
  - 资源类型：Azure App Service（Linux, Python 3.10）
  - 站点名称：`qwen4b-webtest-cn3-0318064255`
  - 访问地址：`https://qwen4b-webtest-cn3-0318064255.chinacloudsites.cn`
  - 启动命令：`gunicorn --bind=0.0.0.0 --timeout 240 app:app`

  ### App Settings

  - `SCM_DO_BUILD_DURING_DEPLOYMENT=true`
  - `INFER_BASE_URL=http://163.228.249.112:8000`
  - `INFER_TIMEOUT_SECONDS=120`
  - `DEFAULT_MODEL_NAME=Qwen3.5-4B`

  ### 客户端调用路径

  1. 浏览器访问 App Service 页面。
  2. 页面提交请求到 App Service 的 `/api/ask`。
  3. App Service 将请求转发到 T4 推理端点（`INFER_BASE_URL`）。
  4. T4 vLLM 返回结果后，由 App Service 回传到浏览器页面展示。

## 3. 资源与目录规划

### 3.1 Azure 资源

- 资源组：`QWEN9B-CN3-RG`
- 虚拟机：`qwen35-4b-t4-vm`
- 区域：`chinanorth3`
- 开放端口：`8000/TCP`（用于 vLLM API）

### 3.2 VM 内路径

- 虚拟环境：`/data/venvs/vllm4b`
- 模型目录：`/data/models/Qwen3.5-4B`
- 日志目录：`/data/logs/`
- 服务单元：`/etc/systemd/system/vllm-qwen4b.service`

> 设计要点：将 venv、模型、缓存放到数据盘 `/data`，避免 OS 盘空间不足导致安装或启动失败。

## 4. 软件工具与用途

- Azure CLI（本地控制面）
  - 用途：创建/管理 VM、执行 RunCommand、配置 NSG
- NVIDIA Driver（VM 内）
  - 用途：提供 T4 GPU 运行时支持
- Python 3 + venv（VM 内）
  - 用途：隔离 vLLM 依赖
- vLLM `0.17.1`（VM 内）
  - 用途：承载 Qwen3.5-4B 推理服务
- Hugging Face 镜像（`https://hf-mirror.com`）
  - 用途：中国网络环境下模型下载加速
- systemd（VM 内）
  - 用途：托管推理服务，保证进程常驻和自动重启
- nvidia-cuda-toolkit（VM 内）
  - 用途：提供 `nvcc`，满足 FlashInfer 首次 JIT 编译依赖

## 5. 精度与硬件约束

- 目标尝试：BF16
- 实际落地：FP16
- 原因：Tesla T4 计算能力为 7.5，不满足 BF16 原生要求（通常需 `compute capability >= 8.0`）

## 6. 部署过程（实操顺序）

1. 创建 T4 VM 并确认 GPU
- 创建 `Standard_NC16as_T4_v3` VM。
- 使用 `nvidia-smi` 验证 GPU 与驱动状态。

2. 准备数据盘与目录
- 挂载数据盘到 `/data`。
- 创建目录：`/data/venvs`、`/data/models`、`/data/logs`。

3. 创建虚拟环境并安装 vLLM
- 在 `/data/venvs/vllm4b` 创建并激活 venv。
- 安装 vLLM 及依赖（建议固定版本）。

4. 下载模型到本地路径
- 使用 HF 镜像下载 `Qwen/Qwen3.5-4B` 到 `/data/models/Qwen3.5-4B`。

5. 配置 systemd 服务
- 编写 `vllm-qwen4b.service`，通过 systemd 启动，而不是依赖一次性 shell 会话。
- 关键启动参数：
  - `--dtype float16`
  - `--max-model-len 1024`
  - `--enforce-eager`
  - `--attention-backend TRITON_ATTN`
  - `--limit-mm-per-prompt '{"image":0,"video":0}'`

6. 放通网络端口
- 在 NSG 中添加入站规则，允许 `TCP/8000`。

7. 修复首次推理潜在故障
- 若出现 FlashInfer JIT 报错缺少 `nvcc`，安装 `nvidia-cuda-toolkit`。

8. 健康检查与功能验证
- 本机检查：`curl http://127.0.0.1:8000/v1/models`
- 公网检查：`curl http://<public-ip>:8000/v1/models`
- 生成验证：`POST /v1/chat/completions`

## 7. 关键服务配置示例

```ini
[Unit]
Description=vLLM Qwen3.5-4B Service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=azureuser
Group=azureuser
WorkingDirectory=/home/azureuser
Environment=PATH=/data/venvs/vllm4b/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart=/data/venvs/vllm4b/bin/vllm serve /data/models/Qwen3.5-4B --host 0.0.0.0 --port 8000 --served-model-name Qwen3.5-4B --dtype float16 --gpu-memory-utilization 0.90 --max-model-len 1024 --enforce-eager --attention-backend TRITON_ATTN --limit-mm-per-prompt '{"image":0,"video":0}'
Restart=always
RestartSec=5
LimitNOFILE=1048576

[Install]
WantedBy=multi-user.target
```

## 8. 验收标准（T4 环境）

- `systemctl is-active vllm-qwen4b.service` 返回 `active`
- `ss -ltnp | grep 8000` 可见监听
- `/v1/models` 返回模型 `Qwen3.5-4B`
- `/v1/chat/completions` 返回 200 且含有效文本
- App Service 首页返回 200，且 `/healthz` 返回 `{"ok":true}`
- 通过 App Service `/api/ask` 能返回 `ok=true`

## 9. 运维常用命令

```bash
# 查看服务状态
systemctl status vllm-qwen4b.service

# 查看最近日志
journalctl -u vllm-qwen4b.service -n 200 --no-pager

# 重启服务
sudo systemctl restart vllm-qwen4b.service

# 本机健康检查
curl -sS http://127.0.0.1:8000/v1/models

# 公网健康检查
curl -sS http://<public-ip>:8000/v1/models
```

## 10. 已知注意事项

- `az vm run-command` 启动的前台/会话绑定进程可能在会话结束后被终止，生产建议统一使用 `systemd`。
- T4 无法稳定落地 BF16，建议直接采用 FP16 参数模板。
- 首次请求可能触发内核编译或初始化，首包延迟会高于稳态延迟。

import logging

from vla_client import action_chunk_broker
from vla_client import websocket_client_policy as _websocket_client_policy
from vla_client.runtime import VLAController as _vlacontroller    # 多-agent 可控 Runtime
from vla_client.runtime.agents import policy_agent as _policy_agent

from examples.mobile_aloha_AgileX import env as _env


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)

    # ====== 硬编码配置 ======
    # agent-safe
    HOST_A = "127.0.0.1"
    PORT_A = 8000
    ACTION_HORIZON_A = 40
    SAFE_MAX_STEPS = 1000   # safe 的 MAX_EPISODE_STEPS

    # agent-fast（可与 safe 用不同端口/模型）
    HOST_B = "127.0.0.1"
    PORT_B = 8001
    ACTION_HORIZON_B = 40
    FAST_MAX_STEPS = 1000   # fast 的 MAX_EPISODE_STEPS

    # 通用
    DEFAULT_MAX_STEPS = 1000   # 某 agent 未配置时的回退值
    MAX_HZ = 50.0

    # ====== 两个独立 WebSocket 策略（也可复用同一端口） ======
    ws_policy_a = _websocket_client_policy.WebsocketClientPolicy(host=HOST_A, port=PORT_A)
    ws_policy_b = _websocket_client_policy.WebsocketClientPolicy(host=HOST_B, port=PORT_B)

    logging.info(f"[A] Server metadata: {ws_policy_a.get_server_metadata()}")
    logging.info(f"[B] Server metadata: {ws_policy_b.get_server_metadata()}")

    # 用 A 的 metadata 初始化环境（含 reset_pose 等）
    metadata = ws_policy_a.get_server_metadata()
    aloha_env = _env.AlohaRealEnvironment(reset_position=metadata.get("reset_pose"))

    # ====== 包装成 PolicyAgent（通过 ActionChunkBroker） ======
    agent_safe = _policy_agent.PolicyAgent(
        policy=action_chunk_broker.ActionChunkBroker(
            policy=ws_policy_a,
            action_horizon=ACTION_HORIZON_A,
        )
    )
    agent_fast = _policy_agent.PolicyAgent(
        policy=action_chunk_broker.ActionChunkBroker(
            policy=ws_policy_b,
            action_horizon=ACTION_HORIZON_B,
        )
    )

    # ====== 多 agent 控制器（按 agent 配置各自 MAX_EPISODE_STEPS，支持热切换） ======
    controller = _vlacontroller.VLABimanualController(
        environment=aloha_env,
        agents={
            "pi05": agent_safe,
            "pi0": agent_fast,
        },
        subscribers=[],
        agent_max_episode_steps={        # 关键：按 agent 配置步数上限
            "pi05": SAFE_MAX_STEPS,
            "pi0": FAST_MAX_STEPS,
        },
        max_hz=MAX_HZ,
        max_episode_steps=DEFAULT_MAX_STEPS,  # 回退值
        initial_agent_name="pi05",
    )

    # ====== 先跑 safe（单回合，最多 SAFE_MAX_STEPS 步或环境 done）======
    controller.start()
    controller.join()

    # ====== 热切换：停 -> 切 fast -> 再跑（单回合，最多 FAST_MAX_STEPS 步或环境 done）=====
    if controller.is_running:
        controller.stop(wait=True)    # 保险；join 后通常已停止
    controller.set_agent("pi05", require_stopped=True)
    controller.start()
    controller.join()

    # 收尾（确保复位）
    controlller.stop(wait=True)


if __name__ == "__main__":
    main()

"""
# 端口转发（示例，按需改 IP/端口）
ssh -N -L 8001:0.0.0.0:8001 -p 4000 root@10.248.19.165
ssh -N -L 8002:0.0.0.0:8002 -p 4000 root@10.248.19.165

# 运行
python -m examples.mobile_aloha_AgileX.lab_main
"""

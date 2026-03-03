import mujoco

# 你的实际安装路径
model_path = "/usr/local/share/mujoco/model/humanoid/humanoid.xml"
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)
print(data)
# 调用计时API确保其他组件正常安装
for _ in range(1000): mujoco.mj_step(model, data)

print("Test done.")

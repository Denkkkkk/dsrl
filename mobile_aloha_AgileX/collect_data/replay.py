import re
import pickle
import numpy as np
import argparse
import cv2
import os
import sys
import os
scripts_path = '/home/mobilealoha/aloha_sim_ws/src/mobile_aloha_sim/arx5_moveit_config/scripts'
sys.path.append(scripts_path)
from interface import EndEffectorPublisher
import time

from pynput import keyboard

publisher = EndEffectorPublisher()
EndEffectorPublisher.start_ros_spin()
def load_pickle(dataset_dir, episode_idx):
    pkl_dataset_path = dataset_dir + "/episode_" + str(episode_idx) + ".pkl"
    """加载数据集文件并提取图像和数据列表"""
    if not os.path.isfile(pkl_dataset_path):
        print(f'Dataset does not exist at \n{pkl_dataset_path}\n')
        exit()

    with open(pkl_dataset_path, 'rb') as file:
        data_list = pickle.load(file)

    return data_list

# 定义一个生成器，用来按顺序返回下一个Frame
def frame_generator(frames):
    for frame in frames:
        yield frame

def get_frame(dataset_dir, episode_idx):
    # 读取文件内容
    txt_path = dataset_dir + "/episode_" + str(episode_idx) + "/log.txt"
    with open(txt_path, "r") as file:
        data = file.read()
    
    # 使用正则表达式提取所有Frame值
    frames = re.findall(r"Frame:\s*(\d+)", data)
    
    # 将结果转换为整数列表
    frames = [int(frame) for frame in frames]
    
    print(frames)
    return frames

def get_data(data_list, t):
    end_effectors = data_list[t]["end-effectors"]
    joint_angles = data_list[t]["joint_angle_degree"]
    frame_data = [
        end_effectors['left']['position'][0],
        end_effectors['left']['position'][1],
        end_effectors['left']['position'][2],
        end_effectors['left']['orientation'][0],
        end_effectors['left']['orientation'][1],
        end_effectors['left']['orientation'][2],
        end_effectors['left']['orientation'][3],
        joint_angles['left'][6],
        end_effectors['right']['position'][0],
        end_effectors['right']['position'][1],
        end_effectors['right']['position'][2],
        end_effectors['right']['orientation'][0],
        end_effectors['right']['orientation'][1],
        end_effectors['right']['orientation'][2],
        end_effectors['right']['orientation'][3],
        joint_angles['right'][6],
    ]
    return frame_data

def main(args):
    print("Loading data...")
    data_list = load_pickle(args.dataset_dir, args.episode_idx)
    print(f"Data loaded: {len(data_list)} entries.")
    
    frames = get_frame(args.dataset_dir, args.episode_idx)
    if not frames:
        print("No frames found in the log file.")
        return
    
    frame_gen = frame_generator(frames)
    print(f"Frames loaded: {frames}")

    print("Press 's' to get the next Frame value. Press 'q' to quit.")

    # 定义监听函数
    def on_press(key):
        try:
            if key.char == 's':
                try:
                    t = next(frame_gen)
                    print(f"Displaying frame {t}")
                    frame_data = get_data(data_list, t)
                    publisher.publish_pose(frame_data)
                    print(frame_data)
                except StopIteration:
                    print("All frames have been displayed.")
                    return False  # 停止监听
            elif key.char == 'q':
                print("Program exited.")
                return False  # 停止监听
        except AttributeError:
            pass

    # 启动监听器
    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', action='store', type=str, help='Dataset dir.', required=True)
    parser.add_argument('--episode_idx', action='store', type=int, help='Episode index.', default=0, required=False)
    args = parser.parse_args()
    main(args)

###python replay.py --dataset_dir ./test_data --episode_idx 0
#python replay.py --dataset_dir ./data/aloha_mobile_dummy --episode_idx 10
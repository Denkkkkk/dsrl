# -- coding: UTF-8
import os
import time
import numpy as np
import h5py
import argparse
import dm_env

import collections
from collections import deque

import rospy
from sensor_msgs.msg import JointState
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import sys
import cv2

##{new for  links##

import tf2_ros
from geometry_msgs.msg import PoseStamped
import json
import time
import pickle
##new for  links}##

# 保存数据函数
def save_data(args, timesteps, actions, dataset_path):
    # 数据字典
    data_size = len(actions)
    data_dict = {
        # 一个是奖励里面的qpos，qvel， effort ,一个是实际发的acition
        '/observations/qpos': [],
        '/observations/qvel': [],
        '/observations/effort': [],
        '/action': [],
        '/base_action': [],
        # '/base_action_t265': [],
    }

    # 相机字典  观察的图像
    for cam_name in args.camera_names:
        data_dict[f'/observations/images/{cam_name}'] = []
        if args.use_depth_image:
            data_dict[f'/observations/images_depth/{cam_name}'] = []

    # len(action): max_timesteps, len(time_steps): max_timesteps + 1
    # 动作长度 遍历动作
    while actions:
        # 循环弹出一个队列
        action = actions.pop(0)   # 动作  当前动作
        ts = timesteps.pop(0)     # 奖励  前一帧

        # 往字典里面添值
        # Timestep返回的qpos，qvel,effort
        data_dict['/observations/qpos'].append(ts.observation['qpos'])
        data_dict['/observations/qvel'].append(ts.observation['qvel'])
        data_dict['/observations/effort'].append(ts.observation['effort'])

        # 实际发的action
        data_dict['/action'].append(action)
        data_dict['/base_action'].append(ts.observation['base_vel'])

        # 相机数据
        # data_dict['/base_action_t265'].append(ts.observation['base_vel_t265'])
        for cam_name in args.camera_names:
            data_dict[f'/observations/images/{cam_name}'].append(ts.observation['images'][cam_name])
            if args.use_depth_image:
                data_dict[f'/observations/images_depth/{cam_name}'].append(ts.observation['images_depth'][cam_name])

    t0 = time.time()
    with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024**2*2) as root:
        # 文本的属性：
        # 1 是否仿真
        # 2 图像是否压缩
        #
        root.attrs['sim'] = False
        root.attrs['compress'] = False

        # 创建一个新的组observations，观测状态组
        # 图像组
        obs = root.create_group('observations')
        image = obs.create_group('images')
        for cam_name in args.camera_names:
            _ = image.create_dataset(cam_name, (data_size, 480, 640, 3), dtype='uint8',
                                         chunks=(1, 480, 640, 3), )
        if args.use_depth_image:
            image_depth = obs.create_group('images_depth')
            for cam_name in args.camera_names:
                _ = image_depth.create_dataset(cam_name, (data_size, 480, 640), dtype='uint16',
                                             chunks=(1, 480, 640), )

        _ = obs.create_dataset('qpos', (data_size, 14))
        _ = obs.create_dataset('qvel', (data_size, 14))
        _ = obs.create_dataset('effort', (data_size, 14))
        _ = root.create_dataset('action', (data_size, 14))
        _ = root.create_dataset('base_action', (data_size, 2))

        # data_dict write into h5py.File
        for name, array in data_dict.items():  
            root[name][...] = array
    print(f'\033[32m\nSaving: {time.time() - t0:.1f} secs. %s \033[0m\n'%dataset_path)

#####{ the new for links

def save_data_json(args, timesteps, actions, dataset_path):
    # 数据字典用于存储每一帧的信息
    data_list = []
    
    # 遍历动作，保存每一帧数据
    while actions:
        # 弹出一个动作和时间步
        action = actions.pop(0)
        ts = timesteps.pop(0)
        
        # 记录图像数据
        images = {}
        for cam_name in args.camera_names:
            images[cam_name] = ts.observation['images'][cam_name]
            if args.use_depth_image:
                images[f"{cam_name}_depth"] = ts.observation['images_depth'][cam_name]
                depth_images_frame={
                "left":images[ 'cam_left_wrist_depth'],
                "right":images[ 'cam_right_wrist_depth'],
                "middle":images['cam_high_depth'],
                 }
        
        images_frame={
            "left":images[ 'cam_left_wrist'],
            "right":images[ 'cam_right_wrist'],
            "middle":images['cam_high'],
        }

        

        # 记录末端执行器的位置和方向
        end_effectors = {
            "left": {
                "position": ts.observation['end_effector/left/position'],
                "orientation": ts.observation['end_effector/left/orientation']
            },
            "right": {
                "position": ts.observation['end_effector/right/position'],
                "orientation": ts.observation['end_effector/right/orientation']
            }
        }

        # 记录关节角度和坐标
        joint_data = {
            "joint_angle_degree": {
                "left": ts.observation['joint_angle_degree/left'],
                "right": ts.observation['joint_angle_degree/right']
            },
            "joint_coordinate": {
                "left": ts.observation['joint_coordinate/left/position'],
                "right": ts.observation['joint_coordinate/right/position']
            }
        }

        #记录qvel 和effort
        qvel_effort_data={
            "qvel":{
                "left": ts.observation['qvel/left'],
                "right": ts.observation['qvel/right']
            },
            "effort":{
                "left": ts.observation['effort/left'],
                "right": ts.observation['effort/right']
            }
        } 

        # 构造每一帧的数据结构
        if not args.use_depth_image:

           frame_data = {
               "images": images_frame,
               "end-effectors": end_effectors,
               "qvel_effort_data":qvel_effort_data,
               **joint_data
           }

        else:
            frame_data = {
               "images": images_frame,
               "end-effectors": end_effectors,
               "qvel_effort_data":qvel_effort_data,
               "depth_images":depth_images_frame,
               **joint_data

            }

        
        #print(end_effectors)
        #print(joint_data)
        #print(images_frame)
        data_list.append(frame_data)

    # 将数据写入JSON文件
    with open(f"{dataset_path}.pkl", 'wb') as file:
        pickle.dump(data_list, file)

    print(f'\033[32m\nData saved to {dataset_path}.pkl successfully.\033[0m\n')


#####the new for links}

class RosOperator:
    def __init__(self, args):
        self.robot_base_deque = None
        self.puppet_arm_right_deque = None
        self.puppet_arm_left_deque = None
        self.master_arm_right_deque = None
        self.master_arm_left_deque = None

##{new for links##

        self.fr_link6_deque = None
        self.fr_link5_deque = None
        self.fr_link4_deque = None
        self.fr_link3_deque = None
        self.fr_link2_deque = None
        self.fr_link1_deque = None

        self.fl_link6_deque = None
        self.fl_link5_deque = None
        self.fl_link4_deque = None
        self.fl_link3_deque = None
        self.fl_link2_deque = None
        self.fl_link1_deque = None



##new for link}s##

        self.img_front_deque = None
        self.img_right_deque = None
        self.img_left_deque = None
        self.img_front_depth_deque = None
        self.img_right_depth_deque = None
        self.img_left_depth_deque = None
        self.bridge = None
        self.args = args
        self.init()
        self.init_ros()

    def init(self):
        self.bridge = CvBridge()
        self.img_left_deque = deque()
        self.img_right_deque = deque()
        self.img_front_deque = deque()
        self.img_left_depth_deque = deque()
        self.img_right_depth_deque = deque()
        self.img_front_depth_deque = deque()
        self.master_arm_left_deque = deque()
        self.master_arm_right_deque = deque()
        self.puppet_arm_left_deque = deque()
        self.puppet_arm_right_deque = deque()
        self.robot_base_deque = deque()

##{new for links##

        self.fr_link6_deque = deque()
        self.fr_link5_deque = deque()
        self.fr_link4_deque = deque()
        self.fr_link3_deque = deque()
        self.fr_link2_deque = deque()
        self.fr_link1_deque = deque()

        self.fl_link6_deque = deque()
        self.fl_link5_deque = deque()
        self.fl_link4_deque = deque()
        self.fl_link3_deque = deque()
        self.fl_link2_deque = deque()
        self.fl_link1_deque = deque()



##new for link}s##

    def get_frame(self):
        # print(len(self.img_left_depth_deque))
        # print(len(self.img_right_depth_deque))
        # print(len(self.img_front_depth_deque))
        # print("ch 0")
        if len(self.img_left_deque) == 0 or len(self.img_right_deque) == 0 or len(self.img_front_deque) == 0 or \
                (self.args.use_depth_image and (len(self.img_left_depth_deque) == 0 or len(self.img_right_depth_deque) == 0 or len(self.img_front_depth_deque) == 0)):
            return False
        if self.args.use_depth_image:
            frame_time = min([self.img_left_deque[-1].header.stamp.to_sec(), self.img_right_deque[-1].header.stamp.to_sec(), self.img_front_deque[-1].header.stamp.to_sec(),
                              self.img_left_depth_deque[-1].header.stamp.to_sec(), self.img_right_depth_deque[-1].header.stamp.to_sec(), self.img_front_depth_deque[-1].header.stamp.to_sec(),
                              #self.fl_link1_deque[-1].header.stamp.to_sec(),self.fl_link5_deque[-1].header.stamp.to_sec(),self.fr_link3_deque[-1].header.stamp.to_sec(),
                              #self.fl_link2_deque[-1].header.stamp.to_sec(),self.fl_link6_deque[-1].header.stamp.to_sec(),self.fr_link4_deque[-1].header.stamp.to_sec(),
                              #self.fl_link3_deque[-1].header.stamp.to_sec(),self.fr_link1_deque[-1].header.stamp.to_sec(),self.fr_link5_deque[-1].header.stamp.to_sec(),
                              #self.fl_link4_deque[-1].header.stamp.to_sec(),self.fr_link2_deque[-1].header.stamp.to_sec(),self.fr_link6_deque[-1].header.stamp.to_sec()                        
                              ])
        else:
            frame_time = min([self.img_left_deque[-1].header.stamp.to_sec(), self.img_right_deque[-1].header.stamp.to_sec(), self.img_front_deque[-1].header.stamp.to_sec(),
                              #self.fl_link1_deque[-1].header.stamp.to_sec(),self.fl_link5_deque[-1].header.stamp.to_sec(),self.fr_link3_deque[-1].header.stamp.to_sec(),
                              #self.fl_link2_deque[-1].header.stamp.to_sec(),self.fl_link6_deque[-1].header.stamp.to_sec(),self.fr_link4_deque[-1].header.stamp.to_sec(),
                              #self.fl_link3_deque[-1].header.stamp.to_sec(),self.fr_link1_deque[-1].header.stamp.to_sec(),self.fr_link5_deque[-1].header.stamp.to_sec(),
                              #self.fl_link4_deque[-1].header.stamp.to_sec(),self.fr_link2_deque[-1].header.stamp.to_sec(),self.fr_link6_deque[-1].header.stamp.to_sec() 
                              ])

        if len(self.img_left_deque) == 0 or self.img_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.img_right_deque) == 0 or self.img_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.img_front_deque) == 0 or self.img_front_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.master_arm_left_deque) == 0 or self.master_arm_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.master_arm_right_deque) == 0 or self.master_arm_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.puppet_arm_left_deque) == 0 or self.puppet_arm_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.puppet_arm_right_deque) == 0 or self.puppet_arm_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
##########{the new for links

        if len(self.fl_link1_deque) == 0 or self.fl_link1_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fl_link2_deque) == 0 or self.fl_link2_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fl_link3_deque) == 0 or self.fl_link3_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fl_link4_deque) == 0 or self.fl_link4_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fl_link5_deque) == 0 or self.fl_link5_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fl_link6_deque) == 0 or self.fl_link6_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fr_link1_deque) == 0 or self.fr_link1_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fr_link2_deque) == 0 or self.fr_link2_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fr_link3_deque) == 0 or self.fr_link3_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fr_link4_deque) == 0 or self.fr_link4_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fr_link5_deque) == 0 or self.fr_link5_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.fr_link6_deque) == 0 or self.fr_link6_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        
###########the new for links}

        if self.args.use_depth_image and (len(self.img_left_depth_deque) == 0 or self.img_left_depth_deque[-1].header.stamp.to_sec() < frame_time):
            return False
        if self.args.use_depth_image and (len(self.img_right_depth_deque) == 0 or self.img_right_depth_deque[-1].header.stamp.to_sec() < frame_time):
            return False
        if self.args.use_depth_image and (len(self.img_front_depth_deque) == 0 or self.img_front_depth_deque[-1].header.stamp.to_sec() < frame_time):
            return False
        if self.args.use_robot_base and (len(self.robot_base_deque) == 0 or self.robot_base_deque[-1].header.stamp.to_sec() < frame_time):
            return False

        while self.img_left_deque[0].header.stamp.to_sec() < frame_time:
            self.img_left_deque.popleft()
        img_left = self.bridge.imgmsg_to_cv2(self.img_left_deque.popleft(), 'passthrough')
        # print("img_left:", img_left.shape)

        while self.img_right_deque[0].header.stamp.to_sec() < frame_time:
            self.img_right_deque.popleft()
        img_right = self.bridge.imgmsg_to_cv2(self.img_right_deque.popleft(), 'passthrough')

        while self.img_front_deque[0].header.stamp.to_sec() < frame_time:
            self.img_front_deque.popleft()
        img_front = self.bridge.imgmsg_to_cv2(self.img_front_deque.popleft(), 'passthrough')

        while self.master_arm_left_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_left_deque.popleft()
        master_arm_left = self.master_arm_left_deque.popleft()

        while self.master_arm_right_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_right_deque.popleft()
        master_arm_right = self.master_arm_right_deque.popleft()

        while self.puppet_arm_left_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_left_deque.popleft()
        puppet_arm_left = self.puppet_arm_left_deque.popleft()

        while self.puppet_arm_right_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_right_deque.popleft()
        puppet_arm_right = self.puppet_arm_right_deque.popleft()


##########{the new for links

        while self.fl_link1_deque[0].header.stamp.to_sec() < frame_time:
            self.fl_link1_deque.popleft()
        fl_link1_pose = self.fl_link1_deque.popleft()

        
        while self.fl_link2_deque[0].header.stamp.to_sec() < frame_time:
            self.fl_link2_deque.popleft()
        fl_link2_pose = self.fl_link2_deque.popleft()
        
        while self.fl_link3_deque[0].header.stamp.to_sec() < frame_time:
            self.fl_link3_deque.popleft()
        fl_link3_pose = self.fl_link3_deque.popleft()
        
        while self.fl_link4_deque[0].header.stamp.to_sec() < frame_time:
            self.fl_link4_deque.popleft()
        fl_link4_pose = self.fl_link4_deque.popleft()
        
        while self.fl_link5_deque[0].header.stamp.to_sec() < frame_time:
            self.fl_link5_deque.popleft()
        fl_link5_pose = self.fl_link5_deque.popleft()
        
        while self.fl_link6_deque[0].header.stamp.to_sec() < frame_time:
            self.fl_link6_deque.popleft()
        fl_link6_pose = self.fl_link6_deque.popleft()

        while self.fr_link1_deque[0].header.stamp.to_sec() < frame_time:
            self.fr_link1_deque.popleft()
        fr_link1_pose = self.fr_link1_deque.popleft()
        
        while self.fr_link2_deque[0].header.stamp.to_sec() < frame_time:
            self.fr_link2_deque.popleft()
        fr_link2_pose = self.fr_link2_deque.popleft()
        
        while self.fr_link3_deque[0].header.stamp.to_sec() < frame_time:
            self.fr_link3_deque.popleft()
        fr_link3_pose = self.fr_link3_deque.popleft()
        
        while self.fr_link4_deque[0].header.stamp.to_sec() < frame_time:
            self.fr_link4_deque.popleft()
        fr_link4_pose = self.fr_link4_deque.popleft()
        
        while self.fr_link5_deque[0].header.stamp.to_sec() < frame_time:
            self.fr_link5_deque.popleft()
        fr_link5_pose = self.fr_link5_deque.popleft()
        
        while self.fr_link6_deque[0].header.stamp.to_sec() < frame_time:
            self.fr_link6_deque.popleft()
        fr_link6_pose = self.fr_link6_deque.popleft()
        
        
###########the new for links}
        
        
        img_left_depth = None
        if self.args.use_depth_image:
            while self.img_left_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_left_depth_deque.popleft()
            img_left_depth = self.bridge.imgmsg_to_cv2(self.img_left_depth_deque.popleft(), 'passthrough')
            top, bottom, left, right = 40, 40, 0, 0
            img_left_depth = cv2.copyMakeBorder(img_left_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        img_right_depth = None
        if self.args.use_depth_image:
            while self.img_right_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_right_depth_deque.popleft()
            img_right_depth = self.bridge.imgmsg_to_cv2(self.img_right_depth_deque.popleft(), 'passthrough')
        top, bottom, left, right = 40, 40, 0, 0
        img_right_depth = cv2.copyMakeBorder(img_right_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        img_front_depth = None
        if self.args.use_depth_image:
            while self.img_front_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_front_depth_deque.popleft()
            img_front_depth = self.bridge.imgmsg_to_cv2(self.img_front_depth_deque.popleft(), 'passthrough')
        top, bottom, left, right = 40, 40, 0, 0
        img_front_depth = cv2.copyMakeBorder(img_front_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        robot_base = None
        if self.args.use_robot_base:
            while self.robot_base_deque[0].header.stamp.to_sec() < frame_time:
                self.robot_base_deque.popleft()
            robot_base = self.robot_base_deque.popleft()


####### {new for the links
        return (img_front, img_left, img_right, img_front_depth, img_left_depth, img_right_depth,
                puppet_arm_left, puppet_arm_right, master_arm_left, master_arm_right, robot_base,
                fl_link1_pose,fl_link2_pose,fl_link3_pose,fl_link4_pose,fl_link5_pose,fl_link6_pose,
                fr_link1_pose,fr_link2_pose,fr_link3_pose,fr_link4_pose,fr_link5_pose,fr_link6_pose)
#####new for the links}
    
    
    def img_left_callback(self, msg):
        if len(self.img_left_deque) >= 2000:
            self.img_left_deque.popleft()
        self.img_left_deque.append(msg)

    def img_right_callback(self, msg):
        if len(self.img_right_deque) >= 2000:
            self.img_right_deque.popleft()
        self.img_right_deque.append(msg)

    def img_front_callback(self, msg):
        if len(self.img_front_deque) >= 2000:
            self.img_front_deque.popleft()
        self.img_front_deque.append(msg)

    def img_left_depth_callback(self, msg):
        if len(self.img_left_depth_deque) >= 2000:
            self.img_left_depth_deque.popleft()
        self.img_left_depth_deque.append(msg)

    def img_right_depth_callback(self, msg):
        if len(self.img_right_depth_deque) >= 2000:
            self.img_right_depth_deque.popleft()
        self.img_right_depth_deque.append(msg)

    def img_front_depth_callback(self, msg):
        if len(self.img_front_depth_deque) >= 2000:
            self.img_front_depth_deque.popleft()
        self.img_front_depth_deque.append(msg)

    def master_arm_left_callback(self, msg):
        if len(self.master_arm_left_deque) >= 2000:
            self.master_arm_left_deque.popleft()
        self.master_arm_left_deque.append(msg)

    def master_arm_right_callback(self, msg):
        if len(self.master_arm_right_deque) >= 2000:
            self.master_arm_right_deque.popleft()
        self.master_arm_right_deque.append(msg)

    def puppet_arm_left_callback(self, msg):
        if len(self.puppet_arm_left_deque) >= 2000:
            self.puppet_arm_left_deque.popleft()
        self.puppet_arm_left_deque.append(msg)

    def puppet_arm_right_callback(self, msg):
        if len(self.puppet_arm_right_deque) >= 2000:
            self.puppet_arm_right_deque.popleft()
        self.puppet_arm_right_deque.append(msg)

    def robot_base_callback(self, msg):
        if len(self.robot_base_deque) >= 2000:
            self.robot_base_deque.popleft()
        self.robot_base_deque.append(msg)

##new for links##

    def fr_link1_callback(self, msg):
        if len(self.fl_link1_deque) >= 2000:
            self.fr_link1_deque.popleft()
           
        self.fr_link1_deque.append(msg)
        #!print(msg)

    def fr_link2_callback(self, msg):
        if len(self.fr_link2_deque) >= 2000:
            self.fr_link2_deque.popleft()
        self.fr_link2_deque.append(msg)

    def fr_link3_callback(self, msg):
        if len(self.fr_link3_deque) >= 2000:
            self.fr_link3_deque.popleft()
        self.fr_link3_deque.append(msg)

    def fr_link4_callback(self, msg):
        if len(self.fr_link4_deque) >= 2000:
            self.fr_link4_deque.popleft()
        self.fr_link4_deque.append(msg)

    def fr_link5_callback(self, msg):
        if len(self.fr_link5_deque) >= 2000:
            self.fr_link5_deque.popleft()
        self.fr_link5_deque.append(msg)

    def fr_link6_callback(self, msg):
        if len(self.fr_link6_deque) >= 2000:
            self.fr_link6_deque.popleft()
        self.fr_link6_deque.append(msg)

    def fl_link1_callback(self, msg):
        if len(self.fl_link1_deque) >= 2000:
            self.fl_link1_deque.popleft()
        self.fl_link1_deque.append(msg)

    def fl_link2_callback(self, msg):
        if len(self.fl_link2_deque) >= 2000:
            self.fl_link2_deque.popleft()
        self.fl_link2_deque.append(msg)

    def fl_link3_callback(self, msg):
        if len(self.fl_link3_deque) >= 2000:
            self.fl_link3_deque.popleft()
        self.fl_link3_deque.append(msg)
        #print(msg)

    def fl_link4_callback(self, msg):
        if len(self.fl_link4_deque) >= 2000:
            self.fl_link4_deque.popleft()
        self.fl_link4_deque.append(msg)

    def fl_link5_callback(self, msg):
        if len(self.fl_link5_deque) >= 2000:
            self.fl_link5_deque.popleft()
        self.fl_link5_deque.append(msg)
        #print(msg)
    
    def fl_link6_callback(self, msg):
        if len(self.fl_link6_deque) >= 2000:
            self.fl_link6_deque.popleft()
        self.fl_link6_deque.append(msg)

##new for links##

    def init_ros(self):
        rospy.init_node('record_episodes', anonymous=True)
        rospy.Subscriber(self.args.img_left_topic, Image, self.img_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_right_topic, Image, self.img_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_front_topic, Image, self.img_front_callback, queue_size=1000, tcp_nodelay=True)
        if self.args.use_depth_image:
            rospy.Subscriber(self.args.img_left_depth_topic, Image, self.img_left_depth_callback, queue_size=1000, tcp_nodelay=True)
            rospy.Subscriber(self.args.img_right_depth_topic, Image, self.img_right_depth_callback, queue_size=1000, tcp_nodelay=True)
            rospy.Subscriber(self.args.img_front_depth_topic, Image, self.img_front_depth_callback, queue_size=1000, tcp_nodelay=True)
        
        rospy.Subscriber(self.args.master_arm_left_topic, JointState, self.master_arm_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.master_arm_right_topic, JointState, self.master_arm_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_left_topic, JointState, self.puppet_arm_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_right_topic, JointState, self.puppet_arm_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.robot_base_topic, Odometry, self.robot_base_callback, queue_size=1000, tcp_nodelay=True)



######{the new for links#########

        rospy.Subscriber(self.args.fr_link1_topic, PoseStamped, self.fr_link1_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fr_link2_topic, PoseStamped, self.fr_link2_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fr_link3_topic, PoseStamped, self.fr_link3_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fr_link4_topic, PoseStamped, self.fr_link4_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fr_link5_topic, PoseStamped, self.fr_link5_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fr_link6_topic, PoseStamped, self.fr_link6_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fl_link1_topic, PoseStamped, self.fl_link1_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fl_link2_topic, PoseStamped, self.fl_link2_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fl_link3_topic, PoseStamped, self.fl_link3_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fl_link4_topic, PoseStamped, self.fl_link4_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fl_link5_topic, PoseStamped, self.fl_link5_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.fl_link6_topic, PoseStamped, self.fl_link6_callback, queue_size=1000, tcp_nodelay=True)

###########the new for links}#########





    def process(self):
        timesteps = []
        actions = []
        # 图像数据
        image = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
        image_dict = dict()
        for cam_name in self.args.camera_names:
            image_dict[cam_name] = image
        count = 0
        
        # input_key = input("please input s:")
        # while input_key != 's' and not rospy.is_shutdown():
        #     input_key = input("please input s:")

        rate = rospy.Rate(self.args.frame_rate)
        print_flag = True

        while (count < self.args.max_timesteps + 1) and not rospy.is_shutdown():
            # 2 收集数据
            result = self.get_frame()
            if not result:
                if print_flag:
                    print("syn fail")
                    print_flag = False
                rate.sleep()
                continue
            print_flag = True
            count += 1
            
            (img_front, img_left, img_right, img_front_depth, img_left_depth, img_right_depth,
                puppet_arm_left, puppet_arm_right, master_arm_left, master_arm_right, robot_base,
                fl_link1_pose,fl_link2_pose,fl_link3_pose,fl_link4_pose,fl_link5_pose,fl_link6_pose,
                fr_link1_pose,fr_link2_pose,fr_link3_pose,fr_link4_pose,fr_link5_pose,fr_link6_pose) = result
            # 2.1 图像信息
            image_dict = dict()
            image_dict[self.args.camera_names[0]] = img_front
            image_dict[self.args.camera_names[1]] = img_left
            image_dict[self.args.camera_names[2]] = img_right

            # 2.2 从臂的信息从臂的状态 机械臂示教模式时 会自动订阅
            obs = collections.OrderedDict()  # 有序的字典
            obs['images'] = image_dict
            if self.args.use_depth_image:
                image_dict_depth = dict()
                image_dict_depth[self.args.camera_names[0]] = img_front_depth
                image_dict_depth[self.args.camera_names[1]] = img_left_depth
                image_dict_depth[self.args.camera_names[2]] = img_right_depth
                obs['images_depth'] = image_dict_depth
            obs['qpos'] = np.concatenate((np.array(puppet_arm_left.position), np.array(puppet_arm_right.position)), axis=0)

            obs['qvel/left'] = np.array(puppet_arm_left.velocity)
            obs['qvel/right'] = np.array(puppet_arm_right.velocity)

            obs['effort/left'] =np.array(puppet_arm_left.effort)
            obs['effort/right']=np.array(puppet_arm_right.effort)
            if self.args.use_robot_base:
                obs['base_vel'] = [robot_base.twist.twist.linear.x, robot_base.twist.twist.angular.z]
            else:
                obs['base_vel'] = [0.0, 0.0]

#######{the new for links
            obs['end_effector/left/position']=np.array([fl_link6_pose.pose.position.x,fl_link6_pose.pose.position.y,fl_link6_pose.pose.position.z])
            #obs['end_effector']['left']['position']=np.array([fl_link6_pose.pose.position.x,fl_link6_pose.pose.position.y,fl_link6_pose.pose.position.z])
            obs['end_effector/left/orientation']=np.array([fl_link6_pose.pose.orientation.x,fl_link6_pose.pose.orientation.y,fl_link6_pose.pose.orientation.x,fl_link6_pose.pose.orientation.w])

            obs['end_effector/right/position']=np.array([fr_link6_pose.pose.position.x,fr_link6_pose.pose.position.y,fr_link6_pose.pose.position.z])
            obs['end_effector/right/orientation']=np.array([fr_link6_pose.pose.orientation.x,fr_link6_pose.pose.orientation.y,fr_link6_pose.pose.orientation.x,fr_link6_pose.pose.orientation.w])
            
            obs['joint_angle_degree/left']=np.array([puppet_arm_left.position[0],puppet_arm_left.position[1],puppet_arm_left.position[2],puppet_arm_left.position[3],puppet_arm_left.position[4],puppet_arm_left.position[5],puppet_arm_left.position[6]])
            obs['joint_angle_degree/right']=np.array([puppet_arm_right.position[0],puppet_arm_right.position[1],puppet_arm_right.position[2],puppet_arm_right.position[3],puppet_arm_right.position[4],puppet_arm_right.position[5],puppet_arm_right.position[6]])
            
            obs['joint_coordinate/right/position']=np.array([
    [fr_link1_pose.pose.position.x, fr_link1_pose.pose.position.y, fr_link1_pose.pose.position.z],
    [fr_link2_pose.pose.position.x, fr_link2_pose.pose.position.y, fr_link2_pose.pose.position.z],
    [fr_link3_pose.pose.position.x, fr_link3_pose.pose.position.y, fr_link3_pose.pose.position.z],
    [fr_link4_pose.pose.position.x, fr_link4_pose.pose.position.y, fr_link4_pose.pose.position.z],
    [fr_link5_pose.pose.position.x, fr_link5_pose.pose.position.y, fr_link5_pose.pose.position.z],
    [fr_link6_pose.pose.position.x, fr_link6_pose.pose.position.y, fr_link6_pose.pose.position.z]])

            obs['joint_coordinate/left/position']=np.array([
    [fl_link1_pose.pose.position.x, fl_link1_pose.pose.position.y, fl_link1_pose.pose.position.z],
    [fl_link2_pose.pose.position.x, fl_link2_pose.pose.position.y, fl_link2_pose.pose.position.z],
    [fl_link3_pose.pose.position.x, fl_link3_pose.pose.position.y, fl_link3_pose.pose.position.z],
    [fl_link4_pose.pose.position.x, fl_link4_pose.pose.position.y, fl_link4_pose.pose.position.z],
    [fl_link5_pose.pose.position.x, fl_link5_pose.pose.position.y, fl_link5_pose.pose.position.z],
    [fl_link6_pose.pose.position.x, fl_link6_pose.pose.position.y, fl_link6_pose.pose.position.z]])
            
            
            
########the new for links}
            # 第一帧 只包含first， fisrt只保存StepType.FIRST
            if count == 1:
                ts = dm_env.TimeStep(
                    step_type=dm_env.StepType.FIRST,
                    reward=None,
                    discount=None,
                    observation=obs)
                timesteps.append(ts)
                continue

            # 时间步
            ts = dm_env.TimeStep(
                step_type=dm_env.StepType.MID,
                reward=None,
                discount=None,
                observation=obs)

            # 主臂保存状态
            action = np.concatenate((np.array(master_arm_left.position), np.array(master_arm_right.position)), axis=0)
            actions.append(action)
            timesteps.append(ts)
            print("Frame data: ", count)
            if rospy.is_shutdown():
                exit(-1)
            rate.sleep()

        print("len(timesteps): ", len(timesteps))
        print("len(actions)  : ", len(actions))
        return timesteps, actions


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', action='store', type=str, help='Dataset_dir.',
                        default="./data", required=False)
    parser.add_argument('--task_name', action='store', type=str, help='Task name.',
                        default="aloha_mobile_dummy", required=False)
    parser.add_argument('--episode_idx', action='store', type=int, help='Episode index.',
                        default=0, required=False)
    
    parser.add_argument('--max_timesteps', action='store', type=int, help='Max_timesteps.',
                        default=500, required=False)

    parser.add_argument('--camera_names', action='store', type=str, help='camera_names',
                        default=['cam_high', 'cam_left_wrist', 'cam_right_wrist'], required=False)
    #  topic name of color image
    parser.add_argument('--img_front_topic', action='store', type=str, help='img_front_topic',
                        default='/camera_f/color/image_raw', required=False)
    parser.add_argument('--img_left_topic', action='store', type=str, help='img_left_topic',
                        default='/camera_l/color/image_raw', required=False)
    parser.add_argument('--img_right_topic', action='store', type=str, help='img_right_topic',
                        default='/camera_r/color/image_raw', required=False)
    
    # topic name of depth image
    parser.add_argument('--img_front_depth_topic', action='store', type=str, help='img_front_depth_topic',
                        default='/camera_f/depth/image_raw', required=False)
    parser.add_argument('--img_left_depth_topic', action='store', type=str, help='img_left_depth_topic',
                        default='/camera_l/depth/image_raw', required=False)
    parser.add_argument('--img_right_depth_topic', action='store', type=str, help='img_right_depth_topic',
                        default='/camera_r/depth/image_raw', required=False)
    
    # topic name of arm
    parser.add_argument('--master_arm_left_topic', action='store', type=str, help='master_arm_left_topic',
                        default='/master/joint_left', required=False)
    parser.add_argument('--master_arm_right_topic', action='store', type=str, help='master_arm_right_topic',
                        default='/master/joint_right', required=False)
    parser.add_argument('--puppet_arm_left_topic', action='store', type=str, help='puppet_arm_left_topic',
                        default='/puppet/joint_left', required=False)
    parser.add_argument('--puppet_arm_right_topic', action='store', type=str, help='puppet_arm_right_topic',
                        default='/puppet/joint_right', required=False)
    
    # topic name of robot_base
    parser.add_argument('--robot_base_topic', action='store', type=str, help='robot_base_topic',
                        default='/odom', required=False)
    
    parser.add_argument('--use_robot_base', action='store', type=bool, help='use_robot_base',
                        default=False, required=False)
    # collect depth image
    parser.add_argument('--use_depth_image', action='store', type=bool, help='use_depth_image',
                        default=False, required=False)
    
    parser.add_argument('--frame_rate', action='store', type=int, help='frame_rate',
                        default=30, required=False)
    
    ###########{the new for links

    parser.add_argument('--fr_link1_topic', action='store', type=str, help='fr_link1_topic',
                        default='/fr_link1_pose', required=False)
    parser.add_argument('--fr_link2_topic', action='store', type=str, help='fr_link2_topic',
                        default='/fr_link2_pose', required=False)
    parser.add_argument('--fr_link3_topic', action='store', type=str, help='fr_link3_topic',
                        default='/fr_link3_pose', required=False)
    parser.add_argument('--fr_link4_topic', action='store', type=str, help='fr_link4_topic',
                        default='/fr_link4_pose', required=False)
    parser.add_argument('--fr_link5_topic', action='store', type=str, help='fr_link5_topic',
                        default='/fr_link5_pose', required=False)
    parser.add_argument('--fr_link6_topic', action='store', type=str, help='fr_link6_topic',
                        default='/fr_link6_pose', required=False)
    parser.add_argument('--fl_link1_topic', action='store', type=str, help='fl_link1_topic',
                        default='/fl_link1_pose', required=False)
    parser.add_argument('--fl_link2_topic', action='store', type=str, help='fl_link2_topic',
                        default='/fl_link2_pose', required=False)
    parser.add_argument('--fl_link3_topic', action='store', type=str, help='fl_link3_topic',
                        default='/fl_link3_pose', required=False)
    parser.add_argument('--fl_link4_topic', action='store', type=str, help='fl_link4_topic',
                        default='/fl_link4_pose', required=False)
    parser.add_argument('--fl_link5_topic', action='store', type=str, help='fl_link5_topic',
                        default='/fl_link5_pose', required=False)
    parser.add_argument('--fl_link6_topic', action='store', type=str, help='fl_link6_topicc',
                        default='/fl_link6_pose', required=False)


    
    ###########}
    
    args = parser.parse_args()
    return args


def main():
    args = get_arguments()
    print(args.use_depth_image)
    ros_operator = RosOperator(args)
    timesteps, actions = ros_operator.process()
    dataset_dir = os.path.join(args.dataset_dir, args.task_name)
    
    if(len(actions) < args.max_timesteps):
        print("\033[31m\nSave failure, please record %s timesteps of data.\033[0m\n" %args.max_timesteps)
        exit(-1)

    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)
    dataset_path = os.path.join(dataset_dir, "episode_" + str(args.episode_idx))
    save_data_json(args, timesteps, actions, dataset_path)


if __name__ == '__main__':
    main()

#python collect_all.py --dataset_dir ./data/aloha_mobile_dummy --max_timesteps 500 --episode_idx 0 --use_depth_image True

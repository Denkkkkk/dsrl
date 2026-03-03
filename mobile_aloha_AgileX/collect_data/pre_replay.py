import pickle
import numpy as np
import argparse
import cv2
import os
import shutil
# 定义数据集路径和帧时间间隔
DT = 0.1
#dataset_path = "/home/zzl/Downloads/test_data/episode_1.pkl"
#dataset_dir = "/home/zzl/Downloads/test_data"


def load_pickle(dataset_dir,episode_idx):

    pkl_dataset_path=dataset_dir+"/episode_"+str(episode_idx)+".pkl"
    """加载数据集文件并提取图像和数据列表"""
    if not os.path.isfile(pkl_dataset_path):
        print(f'Dataset does not exist at \n{pkl_dataset_path}\n')
        exit()

    with open(pkl_dataset_path, 'rb') as file:
        data_list = pickle.load(file)

    images_list = {}
    for frame_data in data_list:
        images = frame_data.get("images", {})
        for cam_name in ["left", "right", "middle"]:
            if cam_name in images:
                images_list.setdefault(cam_name, []).append(images[cam_name])

    image_dict = {cam_name: np.array(frames) for cam_name, frames in images_list.items()}
    return data_list, image_dict

def save_videos(video, data_list, dt, frame_dataset_dir):

    video_path=os.path.join(frame_dataset_dir, 'video.mp4')
    """将图像序列保存为视频并显示关节角度和末端执行器信息"""
    if not video_path:
        print("No output path specified for video.")
        return

    cam_names = list(video.keys())
    all_cam_videos = [video[cam_name] for cam_name in cam_names]
    all_cam_videos = np.concatenate(all_cam_videos, axis=2)

    n_frames, h, w, _ = all_cam_videos.shape
    fps = int(1 / dt)
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # 打开日志文件
    log_file_path = os.path.join(frame_dataset_dir,'log.txt')
    with open(log_file_path, 'w') as log_file:
        for t in range(n_frames):
            image = all_cam_videos[t]
            image = image[:, :, [2, 1, 0]]  # 转换通道 BGR -> RGB

            cv2.imshow("images", image)
            key = cv2.waitKey(int(1000 * dt))  # 根据 dt 调整帧延迟
            out.write(image)

            end_effectors = data_list[t]["end-effectors"]
            joint_angles = data_list[t]["joint_angle_degree"]
            joint_coordinate = data_list[t]['joint_coordinate']

            ## 打印数据
            print(
                "episode_id: ", t, 
            #    f"[{end_effectors['left']['position'][0]},"
            #    f"{end_effectors['left']['position'][1]},"
            #    f"{end_effectors['left']['position'][2]},"
            #    f"{end_effectors['left']['orientation'][0]},"
            #    f"{end_effectors['left']['orientation'][1]},"
            #    f"{end_effectors['left']['orientation'][2]},"
            #    f"{end_effectors['left']['orientation'][3]},"
            #    f"{joint_angles['left'][6]}]"
            )

         
            # 检测按键 's' 并保存数据
            if key == ord('s'):
                log_file.write(f"Frame: {t}\n")
                log_file.write(f"End Effectors: {end_effectors}\n")
                log_file.write(f"Joint Angles: {joint_angles}\n")
                log_file.write(f"Joint Coordinates: {joint_coordinate}\n")
                log_file.write(
                    f"episode_id: {t}, 'left_follow_arm' data: ["
                    f"{end_effectors['left']['position'][0]}, "
                    f"{end_effectors['left']['position'][1]}, "
                    f"{end_effectors['left']['position'][2]}, "
                    f"{end_effectors['left']['orientation'][0]}, "
                    f"{end_effectors['left']['orientation'][1]}, "
                    f"{end_effectors['left']['orientation'][2]}, "
                    f"{end_effectors['left']['orientation'][3]}, "
                    f"{joint_angles['left'][6]}]\n"
                )
                log_file.write(
                    f"episode_id: {t}, 'right_follow_arm' data: ["
                    f"{end_effectors['right']['position'][0]}, "
                    f"{end_effectors['right']['position'][1]}, "
                    f"{end_effectors['right']['position'][2]}, "
                    f"{end_effectors['right']['orientation'][0]}, "
                    f"{end_effectors['right']['orientation'][1]}, "
                    f"{end_effectors['right']['orientation'][2]}, "
                    f"{end_effectors['right']['orientation'][3]}, "
                    f"{joint_angles['right'][6]}]\n"
                )
                log_file.write("-" * 20 + "\n")
                print(f"Data at frame {t} saved to file: {log_file_path}")
                screenshot_path = os.path.join(frame_dataset_dir, f"screenshot_frame_{t}.png")
                cv2.imwrite(screenshot_path, image)
    
    out.release()
    cv2.destroyAllWindows()
    print(f'Saved video to: {video_path}')
    print(f'Saved log to: {log_file_path}')

def main(args):
    data_list, image_dict = load_pickle(args.dataset_dir,args.episode_idx)
    frame_dataset_dir=args.dataset_dir+"/episode_" + str(args.episode_idx)

    if os.path.exists(frame_dataset_dir):
        shutil.rmtree(frame_dataset_dir)
    if not os.path.exists(frame_dataset_dir):
        os.makedirs(frame_dataset_dir)
    #dataset_path = os.path.join(dataset_dir, "episode_" + str(args.episode_idx))
    save_videos(image_dict, data_list, DT, frame_dataset_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', action='store', type=str, help='Dataset dir.', required=True)
    parser.add_argument('--episode_idx', action='store', type=int, help='Episode index.',default=0, required=False)
    args=parser.parse_args()
    main(args)

###python pre_replay.py --dataset_dir ./data/aloha_mobile_dummy --episode_idx 0
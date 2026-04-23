import torch

from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.datasets.feature_utils import hw_to_dataset_features
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.robots.widowxai import WidowXAIFollowerConfig, WidowXAIFollower

MAX_EPISODES = 5000
MAX_STEPS_PER_EPISODE = 20


def main():
    # find ports using lerobot-find-port
    ip_address = "192.168.1.3"  # something like "/dev/tty.usbmodem58760431631"

    # Robot and environment configuration
    # Camera keys must match the name and resolutions of the ones used for training!
    # You can check the camera keys expected by a model in the info.json card on the model card on the Hub
    camera_config = {
        "main": RealSenseCameraConfig(serial_number_or_name="218622276042", width=640, height=480, fps=30),
        "wrist": RealSenseCameraConfig(serial_number_or_name="230422272459", width=640, height=480, fps=30),
    }

    robot_cfg = WidowXAIFollowerConfig(ip_address=ip_address, cameras=camera_config)
    robot = WidowXAIFollower(robot_cfg)
    robot.connect()


    device = torch.device("cuda")  # or "cuda" or "cpu"
    # model_id = "lerobot/pi0_base"
    model_id = "/home/user/outputs_pi0_2/train/pap_pi05_training_2/checkpoints/040000/pretrained_model"
    # model_id = "/home/user/converted_physicalai_eugene"

    model = PI05Policy.from_pretrained(model_id)

    preprocess, postprocess = make_pre_post_processors(
        model.config,
        model_id,
        # This overrides allows to run on MPS, otherwise defaults to CUDA (if available)
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )


    task = "Put resistors into blue bin"  # something like "pick the red block"
    robot_type = "widowxai_follower"  # something like "so100_follower" for multi-embodiment datasets

    # This is used to match the raw observation keys to the keys expected by the policy
    action_features = hw_to_dataset_features(robot.action_features, "action")
    obs_features = hw_to_dataset_features(robot.observation_features, "observation")
    dataset_features = {**action_features, **obs_features}

    for _ in range(MAX_EPISODES):
        for _ in range(MAX_STEPS_PER_EPISODE):
            obs = robot.get_observation()
            obs_frame = build_inference_frame(
                observation=obs, ds_features=dataset_features, device=device, task=task, robot_type=robot_type
            )

            obs = preprocess(obs_frame)

            action = model.select_action(obs)
            action = postprocess(action)
            action = make_robot_action(action, dataset_features)
            robot.send_action(action)

        print("Episode finished! Starting new episode...")


if __name__ == "__main__":
    main()

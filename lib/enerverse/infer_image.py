import sys
import os
import torch
import numpy as np
import math
import glob
import argparse
from PIL import Image
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
import json
import imageio
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scipy.spatial.transform import Rotation
# print(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(__file__)), "enerverse"))
sys.path.insert(2, os.path.join(os.path.dirname(os.path.dirname(__file__)), "enerverse","evac"))
from utils.general_utils import load_checkpoints, instantiate_from_config
from lvdm.data.get_actions import get_actions, parse_h5
from lvdm.data.statistics import StatisticInfo
from libero.libero import benchmark,get_libero_path

def load_model(config):
    model = instantiate_from_config(config.model)
    model = load_checkpoints(model, config.model, ignore_mismatched_sizes=False)
    return model

def load_config(ckp_path):
    config_path='lib/enerverse/train_config_iros_challenge_wm.yaml'

    config_file = config_path
    config = OmegaConf.load(config_file)
    config.model.pretrained_checkpoint = ckp_path
    return config


def get_image(img, n):

    n_previous = 4

    n_history = len(img)
    idx_history = [n_history*_//(n_previous-1) for _ in range(n_previous-1)] + [-1]
    video = img[idx_history].permute(3,0,1,2)/255
    # video = torch.cat([video, img[-1]],dim=0)
    
    return video

def get_action_bias_std(domain_name):
    return torch.tensor(StatisticInfo[domain_name]['mean']).unsqueeze(0), torch.tensor(StatisticInfo[domain_name]['std']).unsqueeze(0)


def get_action(
    actions, n_chunk, chunk, n_previous, sep=1, domain_name="agibotworld"
):
    if n_chunk > 0:
        slices = list(range(0, n_chunk*chunk))
        slices = [0,]*(n_previous-1) + slices
    else:
        slices = None
    # import ipdb
    # ipdb.set_trace()
    assert len(actions)>=2
    actions = np.array(actions[-(chunk+1):])[::sep,...]
    gripper = actions[:,-2:]
    avg_open = np.mean(np.abs(gripper), axis=1)
    max_open = 0.04
    normalized_gripper = np.clip(avg_open / max_open, 0.0, 1.0) * 120
    all_ends_o = Rotation.from_rotvec(actions[:,3:6]).as_quat()
    all_ends_p = actions[:,:3]
    ### repeat first frame
    action, delta_action = get_actions(
        gripper=normalized_gripper[:,None],
        slices=slices,
        delta_act_sidx=n_previous,
        all_ends_p=all_ends_p[:,None],
        all_ends_o=all_ends_o[:,None],
    )
    # action, delta_action = parse_h5(action_path, slices=slices, delta_act_sidx=n_previous) 
    action = torch.FloatTensor(action)
    delta_action = torch.FloatTensor(delta_action)
    delta_act_meanv, delta_act_stdv = get_action_bias_std(domain_name)
    delta_action[:, :6] = (delta_action[:, :6] - sep*delta_act_meanv[:, :6]) / (sep*delta_act_stdv[:, :6])
    # delta_action[:, 7:13] = (delta_action[:, 7:13] - sep*delta_act_meanv[:, 6:]) / (sep*delta_act_stdv[:, 6:])

    return action, delta_action


def get_caminfo_npy(extrinsic_path, intrinsic_path, n):
    c2w = torch.from_numpy(np.load(extrinsic_path))
    w2c = torch.from_numpy(np.linalg.inv(c2w.numpy())).float()
    intrinsic = torch.from_numpy(np.load(intrinsic_path)).float()
    w2c = w2c.unsqueeze(0).repeat(n,1,1)
    c2w = c2w.unsqueeze(0).repeat(n,1,1)
    return c2w, w2c, intrinsic


def get_caminfo_json(extrinsic_path, intrinsic_path, n):
    with open(extrinsic_path, "r") as f:
        info = json.load(f)[0]
        c2w = np.eye(4)
        c2w[:3,:3] = np.array(info["extrinsic"]["rotation_matrix"])
        c2w[:3, 3] = np.array(info["extrinsic"]["translation_vector"])
    c2w = torch.from_numpy(c2w).float()
    w2c = torch.from_numpy(np.linalg.inv(c2w.numpy())).float()
    w2c = w2c.unsqueeze(0).repeat(n,1,1)
    c2w = c2w.unsqueeze(0).repeat(n,1,1)
    with open(intrinsic_path, "r") as f:
        info = json.load(f)["intrinsic"]
    intrinsic = np.eye(3)
    intrinsic[0,0] = info["fx"]
    intrinsic[0,2] = info["ppx"]
    intrinsic[1,1] = info["fy"]
    intrinsic[1,2] = info["ppy"]
    intrinsic = torch.from_numpy(intrinsic).float()
    return c2w, w2c, intrinsic


def create_model(device_id, ckp_path):
    seed_everything(0)
    device = torch.device(f"cuda:{device_id}")

    ### load config
    config = load_config(ckp_path)

    model = load_model(config).to(device=device)
    model.eval()
    return model, config

def write_video(path,images,reverse=False):
    video_writer = imageio.get_writer(path,fps=25)
    for image in images:
        if reverse:
            video_writer.append_data(image[::-1])
        else:
            video_writer.append_data(image)
    video_writer.close()

def infer_image(data_dict, model=None, config=None, video_name=0, sep=1):
    """
        data_dict: {
            'img',
            'actions',
            'extr',
            'intr'
        }
    """
    n_chunk = -1
    gr = 0.7
    cfg = 1.0
    ddim_steps = 27
    save_root = "results/results"
    # import ipdb
    # ipdb.set_trace()
    
    # device = torch.device("cuda:0")
    # import ipdb
    # ipdb.set_trace()
    ### load config
    # config = load_config()

    chunk = config.chunk
    # chunk = 1
    n_previous = config.n_previous
    # if model is None:
    #     model = load_model(config).to(device=device)
    model.eval()

    # import ipdb
    # ipdb.set_trace()
    ### read and repeat image to fille memory frames
    img = get_image(
        data_dict['img'], n_previous
    )

    ###
    action, delta_action = get_action(
        data_dict['actions'], n_chunk, chunk, n_previous,
        sep=sep,
        domain_name="agibotworld"
    )

    n = action.shape[0]
    c2w = torch.from_numpy(data_dict['c2w']).float()
    w2c = torch.from_numpy(np.linalg.inv(c2w.numpy())).float()
    w2c = w2c.unsqueeze(0).repeat(n,1,1)
    c2w = c2w.unsqueeze(0).repeat(n,1,1)
    intrinsic = torch.from_numpy(data_dict['intr']).float()
    # import ipdb
    # ipdb.set_trace()

    n_chunk_to_pred = int(math.ceil((float(n)-n_previous)/chunk))
    save_path = os.path.join(save_root, str(video_name), "video")
    # os.makedirs(save_path, exist_ok=True)
    ### only save n_chunk_to_pred*chunk frames
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        result, _ = model.inference(
            config, img, action, delta_action,
            c2w, w2c, intrinsic,
            save_path, n_chunk_to_pred,
            chunk=chunk, n_previous=n_previous, n_valid=n-n_previous,
            unconditional_guidance_scale=cfg,
            guidanc_erescale=gr,
            ddim_steps=ddim_steps, 
            saving_tag=f"{len(data_dict['actions'])//8}",
            saving_fps = 2,
            saving_video=False,
            video_dir=os.path.join(save_root+"_video", str(video_name), "video")
        )
        torch.cuda.empty_cache()
    # import ipdb
    # ipdb.set_trace()
    return result


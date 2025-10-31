import argparse
import torch
import sys
import os
# print("path"+os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(3, os.path.join(os.path.dirname(os.path.dirname(__file__)), "LLaVA"))
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import process_anyres_image,tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
import torch.nn as nn
import json
import math
from tqdm import tqdm
from decord import VideoReader, cpu

from transformers import AutoConfig

# import cv2
import base64
import openai

from PIL import Image



import numpy as np

def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def parse_args():
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser()

    # Define the command-line arguments
    
    return parser.parse_args()

def load_video(img_lst,args):
    # import ipdb
    # ipdb.set_trace()
    if args.for_get_frames_num == 0:
        return np.zeros((1, 336, 336, 3))
    vr = img_lst
    total_frame_num = len(vr)
    fps = 25
    video_time = total_frame_num / fps
    fps = round(fps)
    frame_idx = [i for i in range(0, len(vr), fps)]
    frame_time = [i/fps for i in frame_idx]
    if len(frame_idx) > args.for_get_frames_num or args.force_sample:
        sample_fps = args.for_get_frames_num
        uniform_sampled_frames = np.linspace(0, total_frame_num - 1, sample_fps, dtype=int)
        frame_idx = uniform_sampled_frames.tolist()
        frame_time = [i/fps for i in frame_idx]
    frame_time = ",".join([f"{i:.2f}s" for i in frame_time])
    # spare_frames = vr.get_batch(frame_idx).asnumpy()
    spare_frames = img_lst[frame_idx]
    # import pdb;pdb.set_trace()

    return spare_frames,frame_time,video_time




def load_video_base64(path):
    video = cv2.VideoCapture(path)

    base64Frames = []
    while video.isOpened():
        success, frame = video.read()
        if not success:
            break
        _, buffer = cv2.imencode(".jpg", frame)
        base64Frames.append(base64.b64encode(buffer).decode("utf-8"))

    video.release()
    # print(len(base64Frames), "frames read.")
    return base64Frames

class MLPResNetBlock(nn.Module):
    """One MLP ResNet block with a residual connection."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.ffn = nn.Sequential(  # feedforward network, similar to the ones in Transformers
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch_size, hidden_dim)
        # We follow the module ordering of "Pre-Layer Normalization" feedforward networks in Transformers as
        # described here: https://arxiv.org/pdf/2002.04745.pdf
        identity = x
        x = self.ffn(x)
        x = x + identity
        return x

class MLPResNet(nn.Module):
    """MLP with residual connection blocks."""
    def __init__(self, num_blocks, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_resnet_blocks.append(MLPResNetBlock(dim=hidden_dim))
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (batch_size, input_dim)
        x = self.layer_norm1(x)  # shape: (batch_size, input_dim)
        x = self.fc1(x)  # shape: (batch_size, hidden_dim)
        x = self.relu(x)  # shape: (batch_size, hidden_dim)
        for block in self.mlp_resnet_blocks:
            x = block(x)  # shape: (batch_size, hidden_dim)
        x = self.layer_norm2(x)  # shape: (batch_size, hidden_dim)
        x = self.fc2(x)  # shape: (batch_size, output_dim)
        return x

class RewardHead(nn.Module):
    def __init__(self, input_dim=3584, hidden_dim=4096, reward_dim=1):
        super().__init__()
        self.layer = MLPResNet(
            num_blocks=2,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
        )
        self.reward_head = nn.Linear(hidden_dim, reward_dim)
        nn.init.constant_(self.reward_head.bias, -3.0)
        nn.init.xavier_uniform_(self.reward_head.weight, gain=0.01)

    def forward(self, hidden_states):
        # B = hidden_states.size(0)
        # x = hidden_states.reshape(B, NUM_ACTIONS_CHUNK, -1)  
        x = hidden_states
        h = self.layer(x)                                           
        r = self.reward_head(h)                                  
        return r

class LLA_Config:
    def __init__(self):
        CONV_MODE = 'qwen_1_5'
        FRAMES = 32
        POOL_STRIDE = 2
        POOL_MODE = 'average'
        NEWLINE_POSITION = 'grid'
        OVERWRITE = True

        self.root_dir = "lib/LLaVA"
        self.ckpt_path = "/mnt/nas-data-5/junjin/pretrained_models/llava/LLaVA-Video-7B-Qwen2/"
        self.save_dir = f'{self.ckpt_path}_{CONV_MODE}_frames_{FRAMES}_stride_{POOL_STRIDE}'
        self.output_dir = f'{self.root_dir}/work_dirs/video_demo/{self.save_dir}'
        self.output_name = 'pred'
        self.model_path = self.ckpt_path
        self.model_base = None
        self.conv_mode = CONV_MODE
        self.mm_resampler_type = 'spatial_pool'
        self.mm_spatial_pool_stride = POOL_STRIDE
        self.mm_spatial_pool_out_channels = 1024
        self.mm_spatial_pool_mode = POOL_MODE
        self.image_aspect_ratio = 'anyres'
        self.image_grid_pinpoints = '[(224, 448), (224, 672), (224, 896), (448, 448), (448, 224), (672, 224), (896, 224)]'
        self.mm_patch_merge_type = "spatial_unpad"
        self.overwrite = OVERWRITE
        self.for_get_frames_num = FRAMES
        self.load_8bit = False
        self.prompt = "Watch the video and determine whether it completes the task: '%s' — answer only 'Yes' or 'No'."
        self.api_key = None
        self.mm_newline_position = NEWLINE_POSITION
        self.force_sample =False
        self.add_time_instruction = False
        self.chunk_idx = 0
        self.cfg_pretrained = None
        self.device_id = -1
        self.mm_vision_tower = "/mnt/nas-data-5/junjin/pretrained_models/siglip-so400m-patch14-384"



def initialize_lla_model(device_id, reward_ckpt):
    lla_cfg = LLA_Config()
    lla_cfg.device_id = device_id
    device_map = {"":device_id}
    if device_id < 0:
        device_map = None
    # Initialize the model
    # import ipdb
    # ipdb.set_trace()
    if "gpt4v" != lla_cfg.model_path:
        model_name = get_model_name_from_path(lla_cfg.model_path)
        # Set model configuration parameters if they exist
        if lla_cfg.overwrite == True:
            overwrite_config = {}
            overwrite_config["mm_spatial_pool_mode"] = lla_cfg.mm_spatial_pool_mode
            overwrite_config["mm_spatial_pool_stride"] = lla_cfg.mm_spatial_pool_stride
            overwrite_config["mm_newline_position"] = lla_cfg.mm_newline_position
            overwrite_config["mm_vision_tower"] = lla_cfg.mm_vision_tower
            cfg_pretrained = AutoConfig.from_pretrained(lla_cfg.model_path)

            # import pdb;pdb.set_trace()
            if "qwen" not in lla_cfg.model_path.lower():
                if "224" in cfg_pretrained.mm_vision_tower:
                    # suppose the length of text tokens is around 1000, from bo's report
                    least_token_number = lla_cfg.for_get_frames_num*(16//lla_cfg.mm_spatial_pool_stride)**2 + 1000
                else:
                    least_token_number = lla_cfg.for_get_frames_num*(24//lla_cfg.mm_spatial_pool_stride)**2 + 1000

                scaling_factor = math.ceil(least_token_number/4096)
                if scaling_factor >= 2:
                    if "vicuna" in cfg_pretrained._name_or_path.lower():
                        print(float(scaling_factor))
                        overwrite_config["rope_scaling"] = {"factor": float(scaling_factor), "type": "linear"}
                    overwrite_config["max_sequence_length"] = 4096 * scaling_factor
                    overwrite_config["tokenizer_model_max_length"] = 4096 * scaling_factor

            model = load_pretrained_model(lla_cfg.model_path, lla_cfg.model_base, model_name, load_8bit=lla_cfg.load_8bit, overwrite_config=overwrite_config, device_map=device_map)
        else:
            model = load_pretrained_model(lla_cfg.model_path, lla_cfg.model_base, model_name, device_map=device_map)
    else:
        pass
    lla_cfg.cfg_pretrained = cfg_pretrained
    reward_head = RewardHead()
    ckpt = torch.load(reward_ckpt,map_location='cpu')["state_dict"]
    state_dict = {}

    for key, val in ckpt.items():
        if key.startswith('reward_head'):
            state_dict[key[12:]] = val
    reward_head.load_state_dict(state_dict)
    reward_head = reward_head.to(torch.float16)
    if device_id >= 0:
        reward_head = reward_head.to(f"cuda:{device_id}")
    for param in reward_head.parameters():
        param.requires_grad = False

    return (model, reward_head), lla_cfg

def run_reward(model, args, imgs,task_description):
    """
    Run inference on ActivityNet QA DataSet using the Video-ChatGPT model.
    """
    device = torch.device(f"cuda:{args.device_id}")
    model, reward_head = model
    tokenizer, model, image_processor, context_len = model
    # import pdb;pdb.set_trace()
    if getattr(model.config, "force_sample", None) is not None:
        args.force_sample = model.config.force_sample
    else:
        args.force_sample = False

    # import pdb;pdb.set_trace()

    if getattr(model.config, "add_time_instruction", None) is not None:
        args.add_time_instruction = model.config.add_time_instruction
    else:
        args.add_time_instruction = False

    # Create the output directory if it doesn't exist
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # output_name = args.output_name
    # answers_file = os.path.join(args.output_dir, f"{output_name}.json")
    # ans_file = open(answers_file, "w")

    # video_path = args.video_path

    # all_video_pathes = []

    # # Check if the video_path is a directory or a file
    # if os.path.isdir(video_path):
    #     # If it's a directory, loop over all files in the directory
    #     for filename in os.listdir(video_path):
    #                 # Load the video file
    #         cur_video_path = os.path.join(video_path, f"{filename}")
    #         all_video_pathes.append(os.path.join(video_path, cur_video_path))
    # else:
    #     # If it's a file, just process the video
    #     all_video_pathes.append(video_path) 

    # import pdb;pdb.set_trace()
    # for video_path in all_video_pathes:

    # sample_set = {}
    question = args.prompt % task_description
    # sample_set["Q"] = question
    # sample_set["video_name"] = video_path

    if "gpt4v" != args.model_path:
        video,frame_time,video_time = load_video(imgs, args)
        video = image_processor.preprocess(video, return_tensors="pt")["pixel_values"].half().to(device)
        video = [video]
 

    # try:
    # Run inference on the video and add the output to the list
    if "gpt4v" != args.model_path:
        qs = question
        if args.add_time_instruction:
            time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {len(video[0])} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
            qs = f'{time_instruciton}\n{qs}'
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
        if tokenizer.pad_token_id is None:
            if "qwen" in tokenizer.name_or_path.lower():
                print("Setting pad token to bos token for qwen model.")
                tokenizer.pad_token_id = 151643
                
        attention_masks = input_ids.ne(tokenizer.pad_token_id).long().to(device)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

        cur_prompt = question
    else:
        prompt = question

    system_error = ""

    if "gpt4v" != args.model_path:


        with torch.inference_mode():
            # model.update_prompt([[cur_prompt]])
            # import pdb;pdb.set_trace()
            # output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=True, temperature=0.2, max_new_tokens=1024, use_cache=True, stopping_criteria=[stopping_criteria])
            if "mistral" not in args.cfg_pretrained._name_or_path.lower():
                output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=False, temperature=0.0, max_new_tokens=1024, top_p=0.1,num_beams=1,use_cache=True, stopping_criteria=[stopping_criteria], return_dict_in_generate=True, output_hidden_states=True)
                # output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=True, temperature=0.2, max_new_tokens=1024, use_cache=True, stopping_criteria=[stopping_criteria])
            else:
                output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=False, temperature=0.0, max_new_tokens=1024, top_p=0.1, num_beams=1, use_cache=True)
                # output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=True, temperature=0.2, max_new_tokens=1024, use_cache=True)
    else:
        openai.api_key = args.api_key  # Your API key here

        max_num_retries = 0
        retry = 5
        PROMPT_MESSAGES = [
            {
                "role": "user",
                "content": [
                    f"These are frames from a video that I want to upload. Answer me one question of this video: {prompt}",
                    *map(lambda x: {"image": x, "resize": 336}, video[0::interval]),
                ],
            },
        ]
        params = {
            "model": "gpt-4-vision-preview", #gpt-4-1106-vision-preview
            "messages": PROMPT_MESSAGES,
            "max_tokens": 1024,
        }
        sucess_flag=False
        while max_num_retries < retry:
            try:
                result = openai.ChatCompletion.create(**params)
                outputs = result.choices[0].message.content
                sucess_flag = True
                break
            except Exception as inst :
                if 'error' in dir(inst):
                    # import pdb;pdb.set_trace()
                    if  inst.error.code == 'rate_limit_exceeded':
                        if "TPM" in inst.error.message:
                            time.sleep(30)
                            continue
                        else:
                            import pdb;pdb.set_trace()
                    elif inst.error.code == 'insufficient_quota':
                        print(f'insufficient_quota key')
                        exit()
                    elif inst.error.code == 'content_policy_violation':
                        print(f'content_policy_violation')
                        system_error = "content_policy_violation"

                        break
                    print('Find error message in response: ',str(inst.error.message), 'error code: ', str(inst.error.code))

                continue
        if not sucess_flag:
            print(f'Calling OpenAI failed after retrying for {max_num_retries} times. Check the logs for details.')
            exit()
    hidden_state = output_ids['hidden_states'][0][-1].mean(dim=1)
    # import ipdb
    # ipdb.set_trace()
    score = reward_head(hidden_state)
    success = torch.sigmoid(score)
    return success[0]
    # if "gpt4v" != args.model_path:
    #     outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    # else:
    #     print(len(video[0::interval]))
    
    # if "mistral" not in args.cfg_pretrained._name_or_path.lower():
    #     if outputs.endswith(stop_str):
    #         outputs = outputs[: -len(stop_str)]

    # outputs = outputs.strip()
    # if outputs == 'Yes':
    #     return True
    # else:
    #     return False
  

def infer_reward(model, args, frames, frame_time, video_time, task_description, device):
    """
    Run inference on ActivityNet QA DataSet using the Video-ChatGPT model.
    """
    # import ipdb
    # ipdb.set_trace()
    # device = torch.device(f"cuda:{args.device_id}")
    tokenizer, model, image_processor, context_len = model
    # import pdb;pdb.set_trace()
    if getattr(model.config, "force_sample", None) is not None:
        args.force_sample = model.config.force_sample
    else:
        args.force_sample = False

    # import pdb;pdb.set_trace()

    if getattr(model.config, "add_time_instruction", None) is not None:
        args.add_time_instruction = model.config.add_time_instruction
    else:
        args.add_time_instruction = False

    # sample_set = {}
    question = args.prompt % task_description
    # sample_set["Q"] = question
    # sample_set["video_name"] = video_path

    if "gpt4v" != args.model_path:
        # video,frame_time,video_time = load_video(imgs, args)
        video = image_processor.preprocess(frames, return_tensors="pt")["pixel_values"].half().to(device)
        video = [video]
 

    # try:
    # Run inference on the video and add the output to the list
    if "gpt4v" != args.model_path:
        qs = question
        if args.add_time_instruction:
            time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {len(video[0])} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
            qs = f'{time_instruciton}\n{qs}'
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
        if tokenizer.pad_token_id is None:
            if "qwen" in tokenizer.name_or_path.lower():
                print("Setting pad token to bos token for qwen model.")
                tokenizer.pad_token_id = 151643
                
        attention_masks = input_ids.ne(tokenizer.pad_token_id).long().to(device)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

        cur_prompt = question
    else:
        prompt = question

    system_error = ""

    if "gpt4v" != args.model_path:


        with torch.inference_mode():
            # model.update_prompt([[cur_prompt]])
            # import pdb;pdb.set_trace()
            # output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=True, temperature=0.2, max_new_tokens=1024, use_cache=True, stopping_criteria=[stopping_criteria])
            if "mistral" not in args.cfg_pretrained._name_or_path.lower():
                output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=False, temperature=0.0, max_new_tokens=1024, top_p=0.1,num_beams=1,use_cache=True, stopping_criteria=[stopping_criteria], return_dict_in_generate=True, output_hidden_states=True)
                # output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=True, temperature=0.2, max_new_tokens=1024, use_cache=True, stopping_criteria=[stopping_criteria])
            else:
                output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=False, temperature=0.0, max_new_tokens=1024, top_p=0.1, num_beams=1, use_cache=True)
                # output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=True, temperature=0.2, max_new_tokens=1024, use_cache=True)
    else:
        openai.api_key = args.api_key  # Your API key here

        max_num_retries = 0
        retry = 5
        PROMPT_MESSAGES = [
            {
                "role": "user",
                "content": [
                    f"These are frames from a video that I want to upload. Answer me one question of this video: {prompt}",
                    *map(lambda x: {"image": x, "resize": 336}, video[0::interval]),
                ],
            },
        ]
        params = {
            "model": "gpt-4-vision-preview", #gpt-4-1106-vision-preview
            "messages": PROMPT_MESSAGES,
            "max_tokens": 1024,
        }
        sucess_flag=False
        while max_num_retries < retry:
            try:
                result = openai.ChatCompletion.create(**params)
                outputs = result.choices[0].message.content
                sucess_flag = True
                break
            except Exception as inst :
                if 'error' in dir(inst):
                    # import pdb;pdb.set_trace()
                    if  inst.error.code == 'rate_limit_exceeded':
                        if "TPM" in inst.error.message:
                            time.sleep(30)
                            continue
                        else:
                            import pdb;pdb.set_trace()
                    elif inst.error.code == 'insufficient_quota':
                        print(f'insufficient_quota key')
                        exit()
                    elif inst.error.code == 'content_policy_violation':
                        print(f'content_policy_violation')
                        system_error = "content_policy_violation"

                        break
                    print('Find error message in response: ',str(inst.error.message), 'error code: ', str(inst.error.code))

                continue
        if not sucess_flag:
            print(f'Calling OpenAI failed after retrying for {max_num_retries} times. Check the logs for details.')
            exit()

    hidden_state = output_ids['hidden_states'][0][-1].mean(dim=1)
    
    return hidden_state
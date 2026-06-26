import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import math
import torch

device = torch.device('cuda')

dis_lr = 0.0001
gen_lr = 0.00015
beta_1 = 0.5
beta_2 = 0.9

img_res = 128      # supported: 32, 64, 128, 256
img_chn = 3
img_scl = math.sqrt(3.0)

adv_w = 1.0
reg_w = 30.0
lazy_reg_every = 8
mse_w = 1.0

batch_size = 16
epochs = 1000

is_cm = False

mask_diffusion = True
cond_dis = False
dis_x0 = True
consist = True

# mask_schedule:
#   linear:
#       p_s = s
#
#   cosine:
#       p_s = sin^2(pi/2 * s)
#
#   log:
#       p_s = 1 - log_base^s
schedule = 'cosine'
T = 6

if schedule == 'log':
    log_base = 0.05
elif schedule == 'power':
    power_exponent = 0.5

eval_model = True
epoch_per_eval = 5
eval_num_samples = 30000

resume_checkpoint = None
# resume_checkpoint = './checkpoints/latest.pt'

ema_decay = 0.9999

amp_dtype = "bf16"
dataset_path = './data/images/celeba_hq'
checkpoint_dir = './checkpoints'
checkpoint_interval = 1

def t_to_p(t):
    if not torch.is_tensor(t):
        t = torch.tensor(t, device=device)

    t = t.to(device=device, dtype=torch.float32)
    tau = t / float(T)

    schedule_name = schedule.lower()

    if schedule_name == "linear":
        p_t = tau

    elif schedule_name == "cosine":
        p_t = torch.sin(0.5 * math.pi * tau).pow(2)

    elif schedule_name == "log":
        p_t = 1.0 - log_base ** tau

    elif schedule_name == "power":
        p_t = tau.pow(power_exponent)


    else:
        raise RuntimeError(f"Unknown schedule: {schedule}")

    p_t = torch.where(t <= 0.0, torch.zeros_like(p_t), p_t)
    p_t = torch.where(t >= float(T), torch.ones_like(p_t), p_t)

    return p_t.clamp(0.0, 1.0)

def t_dist(batch_size):
    t = torch.randint(0, T, (1,), device=device)
    return t.expand(batch_size)

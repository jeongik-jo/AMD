import os
import time
import copy
import numpy as np
import torch

import models
import train
import evaluate
import hyperparameters as hp


def save_checkpoint(path, epoch, dis, gen, gen_ema, dis_opt, gen_opt):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "dis": dis.state_dict(),
            "gen": gen.state_dict(),
            "gen_ema": gen_ema.state_dict(),
            "dis_opt": dis_opt.state_dict(),
            "gen_opt": gen_opt.state_dict(),
            "eval_results": evaluate.get_results_state(),
        },
        path,
    )


def load_checkpoint(path, dis, gen, gen_ema, dis_opt, gen_opt):
    checkpoint = torch.load(
        path,
        map_location=hp.device,
        weights_only=False,
    )

    dis.load_state_dict(checkpoint["dis"])
    gen.load_state_dict(checkpoint["gen"])

    if "gen_ema" in checkpoint:
        gen_ema.load_state_dict(checkpoint["gen_ema"])
    else:
        gen_ema.load_state_dict(checkpoint["gen"])

    dis_opt.load_state_dict(checkpoint["dis_opt"])
    gen_opt.load_state_dict(checkpoint["gen_opt"])

    evaluate.load_results_state(checkpoint.get("eval_results"))

    return int(checkpoint["epoch"]) + 1


def save_checkpoints(epoch, dis, gen, gen_ema, dis_opt, gen_opt):
    epoch_path = os.path.join(
        hp.checkpoint_dir,
        f"epoch_{epoch}.pt",
    )

    latest_path = os.path.join(
        hp.checkpoint_dir,
        "latest.pt",
    )

    save_checkpoint(
        epoch_path,
        epoch,
        dis,
        gen,
        gen_ema,
        dis_opt,
        gen_opt,
    )

    save_checkpoint(
        latest_path,
        epoch,
        dis,
        gen,
        gen_ema,
        dis_opt,
        gen_opt,
    )

    print(f"checkpoint saved: {epoch_path}")


def main():
    np.set_printoptions(suppress=True)

    dis = models.Discriminator().to(hp.device)
    gen = models.Generator().to(hp.device)

    gen_ema = copy.deepcopy(gen).eval()
    for param in gen_ema.parameters():
        param.requires_grad_(False)

    dis_opt = torch.optim.Adam(
        dis.parameters(),
        lr=hp.dis_lr,
        betas=(hp.beta_1, hp.beta_2),
    )

    gen_opt = torch.optim.Adam(
        gen.parameters(),
        lr=hp.gen_lr,
        betas=(hp.beta_1, hp.beta_2),
    )

    start_epoch = 0

    if hp.resume_checkpoint is not None:
        start_epoch = load_checkpoint(
            hp.resume_checkpoint,
            dis,
            gen,
            gen_ema,
            dis_opt,
            gen_opt,
        )

        print(
            f"resumed from checkpoint: {hp.resume_checkpoint} "
            f"(start_epoch={start_epoch})"
        )

    for epoch in range(start_epoch, hp.epochs):
        epoch_start = time.time()

        print(f"\nepoch {epoch}")
        print("training...")

        train_results = train.train(
            dis=dis,
            gen=gen,
            dis_opt=dis_opt,
            gen_opt=gen_opt,
            gen_ema=gen_ema,
        )

        print("training time:", time.time() - epoch_start, "\n")

        print("saving samples...")
        evaluate.save_samples(gen_ema, epoch)
        print("samples saved\n")

        do_eval = (
            hp.eval_model
            and (epoch + 1) % hp.epoch_per_eval == 0
        )

        if do_eval:
            eval_start = time.time()

            print("evaluating...")

            eval_results = evaluate.eval(gen_ema)

            # Saves numeric histories and figures every eval epoch.
            evaluate.save_figures(
                train_results=train_results,
                eval_results=eval_results,
            )

            print("eval results and figures saved")
            print("eval time:", time.time() - eval_start, "\n")

        do_checkpoint = (
            (
                hp.checkpoint_interval > 0
                and (epoch + 1) % hp.checkpoint_interval == 0
            )
            or (epoch + 1) == hp.epochs
        )

        if do_checkpoint:
            save_checkpoints(
                epoch=epoch,
                dis=dis,
                gen=gen,
                gen_ema=gen_ema,
                dis_opt=dis_opt,
                gen_opt=gen_opt,
            )


if __name__ == "__main__":
    main()
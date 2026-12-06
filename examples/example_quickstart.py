import argparse
import logging
import os
import tempfile

from flopy_surrogate import MLPHeadPredictor, SurrogateSimulator
from flopy_surrogate.env.mf6_env import MF6FileEnv, find_mf6_binary
from flopy_surrogate.utils import plot_head_comparison, set_global_seed

logger = logging.getLogger("flopy_surrogate.examples.quickstart")


def main():
    parser = argparse.ArgumentParser(description="Quickstart example for FloPySurrogate")
    parser.add_argument("--steps", type=int, default=10, help="Number of simulation steps")
    parser.add_argument("--samples", type=int, default=200, help="Number of training samples")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_global_seed(args.seed)

    logger.info("1. Create a MODFLOW 6 model")
    logger.info("-" * 50)

    env = MF6FileEnv(
        nrow=10,
        ncol=10,
        delr=100.0,
        delc=100.0,
        top=10.0,
        botm=[0.0],
        hk_median=1.0,
        hk_sigma=0.0,  # Homogeneous media for simplicity
        strt=5.0,
        chd_left_head=5.0,
        chd_right_head=3.0,
        wells={"1,1": -0.1},
        mf6_binary=os.environ.get("MF6_BIN", find_mf6_binary("linux")),
        workdir=tempfile.mkdtemp(prefix="flopy_surrogate_quickstart_"),
    )
    env.build(force=True)
    env.solve()

    logger.info("2. Generate a dataset of parameter -> head mappings")
    logger.info("-" * 50)

    X, Y = env.generate_dataset(
        param_ranges={"well_1,1": (-0.3, -0.05)},
        n_samples=args.samples,
        seed=args.seed,
    )
    logger.info(f"Dataset shape: X={X.shape}, Y={Y.shape}")

    logger.info("3. Train the surrogate on the parameter -> head mapping")
    logger.info("-" * 50)

    # Use parameter-to-head model for training, state-to-state model for simulation
    param_model = MLPHeadPredictor(
        in_dim=X.shape[1],
        out_dim=Y.shape[1],
        hidden_dims=(100, 100),
    )
    state_model = MLPHeadPredictor(
        in_dim=Y.shape[1],
        out_dim=Y.shape[1],
        hidden_dims=(100, 100),
    )
    sim = SurrogateSimulator(model=param_model, env=env, rebase_every=10)
    hist = sim.train(X, Y, epochs=args.epochs, batch_size=32, lr=1e-3, patience=10)
    # For simulation, use state-to-state model
    sim_state = SurrogateSimulator(model=state_model, env=env, rebase_every=10)
    print(f"Final train loss: {hist['train_loss'][-1]:.6f}")

    logger.info("4. Run a surrogate trajectory")
    logger.info("-" * 50)

    # Use a head field from the dataset as initial state for state-to-state model
    x_init = Y[0]  # Shape (100,) for 10x10 grid
    trajectory = sim_state.run(x_init, total_steps=args.steps)
    print(f"\nTrajectory length: {len(trajectory)} ({args.steps} steps + initial)")

    logger.info("5. Compare the surrogate against one real MODFLOW solve")
    logger.info("-" * 50)

    env.step(n=1)
    logger.info("Real MODFLOW heads: %s", env.get_state())

    plot_head_comparison(trajectory[-1], env.get_state(), nrow=10, ncol=10)


if __name__ == "__main__":
    main()

"""Run the supervisor-researcher baseline without retries."""

from evaluation.run_evaluation import main


if __name__ == "__main__":
    main(default_variant="multi_agent")

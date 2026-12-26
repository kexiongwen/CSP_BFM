"""Run Section 6.1 scenario 2 with the native CUSP official initialization."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from simulation_studies._runner import main

    main(2, "official")

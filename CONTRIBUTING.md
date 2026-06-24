# Contributing to KR-GT V18 Pipeline

We welcome contributions to improve the performance, scalability, and biological features of the Gene Regulatory Network Inference & Murburn Aging Pipeline.

## Code Standards
- **Modular Design:** Keep logic separated by function inside the `src/` directory. Do not add monolithic scripts to the root of the repository.
- **Configuration:** All constants, directories, thresholds, and hyperparameters must reside in `configs/config.yaml`. Do not write hardcoded paths or parameters in package code.
- **Python Conventions:** Adhere to PEP 8 guidelines. Write clean docstrings and type annotations where appropriate.

## Process
1. Fork the repository and create your feature branch: `git checkout -b feature/my-amazing-feature`.
2. Implement your changes, ensuring code is cleanly modularized.
3. Test your changes locally: `python main.py --all`.
4. Commit your changes with descriptive messages: `git commit -m 'Add support for X'`.
5. Push to the branch: `git push origin feature/my-amazing-feature`.
6. Submit a Pull Request describing your implementation details.

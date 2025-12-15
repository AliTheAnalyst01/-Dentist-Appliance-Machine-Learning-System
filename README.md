# Dentist Appliance ML

"Dentist Appliance ML" is designed to train, evaluate, deploy, and monitor machine learning models for dental appliance applications.

In this repository, you'll find the code to build a fully-fledged, end-to-end machine learning system that you can use as a starting point for your own projects.

## Running in a Development Container

The best way to clone and run the source code from this repository is using a Development Container.

[![Open in Dev Containers](https://img.shields.io/static/v1?label=Dev%20Containers&message=Open&color=blue)](https://vscode.dev/redirect?url=vscode://ms-vscode-remote.remote-containers/cloneInVolume?url=https://github.com/AliFaizanCplusoft/Dentist_Appliance_ML)

Most Integrated Development Environments support Development Containers. If you have Visual Studio Code and Docker installed, you can click the badge above or [this link](https://vscode.dev/redirect?url=vscode://ms-vscode-remote.remote-containers/cloneInVolume?url=https://github.com/AliFaizanCplusoft/Dentist_Appliance_ML) to automatically install the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers), clone the repository into a container volume, and spin up a container.

A Development Container is a Docker container configured as a fully functional development environment isolated from your operating system. You can use your IDE to edit, build, and run the project without spending time setting up your local environment or worrying about altering it.

You can find more information about Development Containers in the [Dev Containers documentation](https://code.visualstudio.com/docs/devcontainers/containers).

## Running on Google's Project IDX

An alternative way to run the project is using Google's Project IDX. Clicking the button below will create and configure a development environment you can access directly from your browser:

<a href="https://idx.google.com/new?template=https%3A%2F%2Fgithub.com%2FAliFaizanCplusoft%2FDentist_Appliance_ML%2F">
  <img
    height="32"
    alt="Open in IDX"
    src="https://cdn.idx.dev/btn/open_dark_32.svg">
</a>

*Note:* Project IDX is an experimental Google product and it might be unstable at times. If you are planning to take full advantage of this repository, and modify it for your own purposes, running in a Development Container is the best option.

## Running the project locally

If you prefer to run the project on your local environment, you can start by cloning the repository:
sh
git clone https://github.com/AliFaizanCplusoft/Dentist_Appliance_ML.git
cd Dentist_Appliance_ML### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- [just](https://github.com/casey/just) command runner

### Setup

1. Install dependencies:
   uv sync
   2. Activate the virtual environment:
   
   source .venv/bin/activate
   # Or use: uv run <command>
   3. Run MLflow server:
   just mlflow
   # Or: uv run mlflow server --host 127.0.0.1 --port 5000
   
## Contributing

If you find any problems with the code or have any ideas on improving it, please open an issue and share your recommendations.
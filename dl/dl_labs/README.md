# Deep Learning · Labs

Hands-on labs of the [deep learning lectures](../README.md). Each lab lasts one hour and is done in class, in pairs.

| Lecture | Notebook | Topic |
|---|---|---|
| **1. MLP** | [`lecture1_lab1_mlp_from_scratch.ipynb`](lecture1_lab1_mlp_from_scratch.ipynb) | Lab 1: build a small neural network from its pieces, on 2D data |
| | [`lecture1_lab2_design_modern_mlp.ipynb`](lecture1_lab2_design_modern_mlp.ipynb) | Lab 2: design and train a modern MLP on images of clothes |
| **2. Computer vision** | *in preparation* | |
| **3. LLM** | *in preparation* | |

**Do parts 1 and 2 at home, before the class.** They take 15 to 30 minutes, mostly downloads.

1. [Install the environment](#1-install-the-environment)
2. [Open and run the labs in VS Code](#2-open-and-run-the-labs-in-vs-code)
3. [The labs](#3-the-labs)
   - [Lecture 1 · MLP labs](#lecture-1--mlp-labs)
   - [Lecture 2 · Computer vision labs](#lecture-2--computer-vision-labs)
   - [Lecture 3 · LLM labs](#lecture-3--llm-labs)
4. [Problems and solutions](#4-problems-and-solutions)

---

## 1. Install the environment

You need three things: **VS Code** (the editor), **pixi** (a tool that installs Python and its packages), and the **Python environment** of the labs, stored in the folder `.pixi`.

You do not need to install Python yourself: pixi does it. This does not modify any Python already on your computer. You need about 2 GB of free disk space.

### 1.1 Install VS Code and its extensions

1. Download VS Code from <https://code.visualstudio.com> and install it.
   - **Windows**: run the installer and keep the default options.
   - **macOS**: open the downloaded file, then move *Visual Studio Code* to the *Applications* folder.
   - **Linux**: install the `.deb` package (Ubuntu, Debian) or the `.rpm` package (Fedora).
2. Open VS Code. Click the **Extensions** icon in the left bar (`Ctrl+Shift+X`, Mac: `Cmd+Shift+X`).
3. Install these two extensions, published by **Microsoft**:
   - **Python**
   - **Jupyter**

### 1.2 Install pixi

**Already installed?** The labs need pixi **0.70 or later**. Check with `pixi --version`, update with `pixi self-update` if needed, and go to 1.3.

Otherwise, open a terminal and run **one** command.

**Windows** (open *PowerShell* from the Start menu)

```powershell
powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"
```

**macOS and Linux** (open *Terminal*)

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

**Close the terminal and open a new one**, then check:

```bash
pixi --version
```

### 1.3 Download the labs

Choose a folder that is **not** synchronized with OneDrive, iCloud or Dropbox: the environment contains thousands of files. Your home folder is a good choice.

**With git**

```bash
cd ~
git clone https://github.com/duchesnay/pystatsml.git
cd pystatsml/dl/dl_labs
```

**Without git**

1. Download [the ZIP file of the repository](https://github.com/duchesnay/pystatsml/archive/refs/heads/master.zip) and extract it into your home folder. You get a folder `pystatsml-master`.
2. In the terminal, go to the folder of the labs:

```bash
cd ~/pystatsml-master/dl/dl_labs
```

If you extracted the file elsewhere, adapt the path. On Windows, the extraction can create two nested folders `pystatsml-master`.

### 1.4 Create the Python environment

Stay in the folder `dl_labs`. The command is the same on **all systems** (Windows, Linux, Mac with an Apple or Intel chip):

```bash
pixi install
```

pixi reads `pixi.toml` (the list of packages) and `pixi.lock` (their exact versions, the same for everybody), then downloads Python 3.12, PyTorch (version without GPU), NumPy, Matplotlib and the notebook kernel into the folder `.pixi`.

### 1.5 Check the installation

In the same folder:

```bash
pixi run check
```

Two lines are displayed at the end. The first one must contain `dl_labs` and `.pixi`. The second one must end with `OK`.

> The repository also contains a `pixi.toml` at its root, with the larger environment of the PyStatsML course. Always run the pixi commands from `dl_labs`.

---

## 2. Open and run the labs in VS Code

### 2.1 Open the folder

1. In VS Code: **File → Open Folder…** and select the folder **`dl_labs`** (inside `pystatsml/dl`). Do not open the whole repository, nor only a notebook: VS Code would not find the environment.
2. If VS Code asks whether you trust the authors of the files, answer **Yes**. Otherwise the code cannot run.
3. If VS Code proposes to install the recommended extensions, accept.

### 2.2 The Python used by VS Code

There is nothing to do: the file `.vscode/settings.json` already tells VS Code to use the environment created by pixi, on all systems.

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/.pixi/envs/default"
}
```

Your folder contains:

```text
dl_labs/
├── .pixi/                                    created by pixi install, do not modify
├── .vscode/
│   ├── extensions.json                       recommended extensions
│   └── settings.json                         Python used by VS Code
├── lecture1_lab1_mlp_from_scratch.ipynb
├── lecture1_lab2_design_modern_mlp.ipynb
├── pixi.lock                                 exact versions of the packages
├── pixi.toml                                 list of packages
└── README.md
```

VS Code sometimes displays *Default interpreter path … could not be resolved* when it starts. Ignore this message if the kernel of step 2.3 works.

### 2.3 Open a notebook and select its kernel

The *kernel* is the Python that runs the cells. **Each notebook has its own choice of kernel, so do this for both labs.**

1. In the file explorer of VS Code, make a **personal copy** of the notebook: right-click on `lecture1_lab1_mlp_from_scratch.ipynb` → *Copy*, then right-click on an empty area → *Paste*. Rename the copy `my_lecture1_lab1.ipynb`. You keep the original, and `git pull` will not conflict with your work.
2. Open your copy and click **Select Kernel**, at the top right of the notebook.
3. Choose **Python Environments…**, then the environment whose path contains **`.pixi`** (Python 3.12, often named `default`). If you do not see this menu, first click **Select Another Kernel…**.

**Check.** Add a cell at the top of the notebook (button **+ Code**), paste this line and run it. The result must contain `.pixi`.

```python
import sys; print(sys.executable)
```

You can then delete this cell.

**The environment is not in the list?** Close VS Code, go to the folder `dl_labs` in the terminal (1.3), and start VS Code from there with the command below. Then select the kernel again.

```bash
pixi run code .
```

On macOS, the command `code` must first be installed: in VS Code, press `Cmd+Shift+P` and run *Shell Command: Install 'code' command in PATH*.

### 2.4 Run the cells

| Action | How |
|---|---|
| Run a cell and go to the next one | `Shift + Enter` |
| Run a cell and stay on it | `Ctrl + Enter`, or the ▷ button on its left |
| Stop a cell that takes too long | the ■ button on its left, or **Interrupt** at the top |
| Start again from zero | **Restart** at the top, then run all the cells again from the first one |

Two rules:

- **Run the cells in order, from top to bottom.** A cell uses the results of the previous ones.
- **After you modify a cell, run it again**, and then run the check cell below it. Otherwise Python still uses the old version.

### 2.5 Uncomment and move lines

In the labs, you do not write code: you uncomment lines and put them in the right order. **Click inside the cell first**, on the line to modify.

| Action | Windows, Linux | macOS | Menu |
|---|---|---|---|
| Comment or uncomment a line | `Ctrl + /` | `Cmd + /` | *Edit → Toggle Line Comment* |
| Move a line up or down | `Alt + ↑` or `↓` | `Option + ↑` or `↓` | *Selection → Move Line Up / Down* |
| Undo | `Ctrl + Z` | `Cmd + Z` | *Edit → Undo* |

**The shortcut `Ctrl + /` does not work?** This is common on non-English keyboards, such as AZERTY. Use the menu *Edit → Toggle Line Comment*: it also displays the right shortcut for your keyboard.

To move several lines together, select them first.

### 2.6 Last step at home: download the data of Lab 2

Open your copy of Lab 2, select its kernel (2.3), and run the first two code cells (the *rescue* cell and *Step 0*). This downloads 30 MB into the folder `data_fashion`. The installation is complete **when you see 20 images of clothes**.

---

## 3. The labs

### How a lab works

The cells marked 🧩 contain the right lines of code, but **in the wrong order and commented out**. Some lines are **traps**: they look correct, but they are wrong and must stay commented.

For each 🧩 cell:

1. **Read** the text above it: it says how many lines you need.
2. **Discuss** with your partner: which line comes first, and why?
3. **Uncomment** the right lines and **move** them into order. Keep the indentation (the spaces at the start of the line).
4. **Run** the cell, then the **✅ check** below it. If you see ❌, read the message: it gives a hint.
5. Answer the **❓ questions** orally with your partner.

Example, with one trap:

```python
# Given                                   # Your solution
def average(values):                      def average(values):
    # return total / n                        n = len(values)
    # total = sum(values)                     total = sum(values)
    # n = len(values)                         return total / n
    # return total * n                        # return total * n
```

**Advice**

- One person uses the keyboard, the other one explains. Change roles at each step.
- Keep the [lecture slides](../README.md) open: each step gives the slide numbers.
- Do not try all the orders at random: you will have to **explain** your solution.
- Respect the time of each step. If the time is up, run `rescue(2)` in a new cell to display the solution of step 2, understand it, and go on. In Lecture 1, Lab 2, step 3 has two parts: `rescue("3a")` and `rescue("3b")`.
- The lines after a missing 🧩 cell cannot work. Finish a step before you start the next one.

### Lecture 1 · MLP labs

Slides: [Lecture 1 - Foundations (MLP)](https://docs.google.com/presentation/d/1UhupmsjQgiJfZA_mY1CzdqGfM-tJY19avJWheyoGtKc/edit?usp=sharing). The slide numbers below refer to it.

#### Lab 1 · Build an MLP from its pieces (1 hour)

Notebook: [`lecture1_lab1_mlp_from_scratch.ipynb`](lecture1_lab1_mlp_from_scratch.ipynb)

**Goal.** Understand what happens inside a neural network, by building one with NumPy only: no deep learning library.

**Data.** 100 points in 2D, in two classes with the shape of two interleaved moons. In 2D, you can see the decision of the network.

| Step | What you do | Slides | Time |
|---|---|---|---|
| 0 | Look at the data and at the limit of one neuron | 10, 13–14 | 7 min |
| 1 🧩 | Forward pass: from the inputs to the prediction | 15–17 | 8 min |
| 2 🧩 | Loss: measure the error | 22–23 | 4 min |
| 3 🧩 | Backpropagation: compute the gradients | 28–34 | 14 min |
| 4 🧩 | Training loop: repeat over mini-batches | 26–27, 35 | 7 min |
| 5 | Experiments: learning rate, number of units, initialization, weight decay | 38, 42, 44, 49 | 12 min |
| 6 | Prepare your explanation | | 3 min |

**In step 5**, say what you expect *before* you run each experiment, then fill in the table of the notebook (double-click on it to edit it).

**At the end, you can**

- explain each line of the forward and backward passes, and the shape of each matrix;
- relate the hidden units to the shape of the decision boundary;
- recognize on a figure a bad learning rate, a bad initialization, and overfitting.

**Finished early?** The bonus asks you to build the same network in PyTorch.

#### Lab 2 · Design a modern MLP (1 hour)

Notebook: [`lecture1_lab2_design_modern_mlp.ipynb`](lecture1_lab2_design_modern_mlp.ipynb)

**Goal.** Assemble a complete PyTorch training recipe, then use it to design the best MLP you can.

**Data.** Fashion-MNIST: images of clothes, 28 × 28 pixels, 10 classes. You use 20,000 images for the experiments, 55,000 for the final training, 5,000 for validation and 10,000 for the test. No GPU is needed.

| Step | What you do | Slides | Time |
|---|---|---|---|
| 0 | Load and look at the data | | 4 min |
| 1 🧩 | Standardize the data, without data leakage | 50 | 4 min |
| 2 🧩 | Architecture: linear layer, normalization, activation, dropout | 42–45 | 7 min |
| 3 🧩 | Evaluation function and training loop | 35, 40–41, 49, 53 | 12 min |
| 4 🧩 | **Design your MLP: 6 experiments** | 37–50 | 18 min |
| 5 | Final training, then test, **only once** | 49 | 7 min |
| 6 | Prepare your explanation | | 3 min |

**The method for step 4**

1. Start from the network of the lecture (784 → 16 → 16 → 10): about 85 % accuracy.
2. Look at the curves. Is the training loss too high (**underfitting**)? Is the gap between training and validation too large (**overfitting**)?
3. Choose **one** change that answers this problem, by copying a value from the bank. Say what you expect.
4. Change the name of the experiment and run the cell again. The result is added to the logbook.

**Rules**

- Six experiments in total, including the baseline. Think first, then run.
- Change **one thing at a time**. Otherwise you do not know what helped.
- Do not trust a difference below about 1 point: it can be due to chance.
- Use the **test set only once**, at the end, and do not change your design afterwards.

**Computing time.** An experiment takes about 5 to 30 seconds, and the final training 1 to 3 minutes. If your computer is slow, use `epochs=10` for the final training. Plug in your laptop: many computers are slower on battery.

**At the end, you can**

- build and train an MLP in PyTorch, with normalization, dropout, a learning-rate schedule and early stopping;
- diagnose underfitting and overfitting, and choose the right tool;
- compare models correctly with training, validation and test sets.

#### Present your solution

After each lab, pairs explain their work at the board, with the notebook on the screen: **about 3 minutes, both people speak**.

**Lab 1: one step of your choice**

1. Why must the lines be in this order?
2. Which trap did you reject, and what would it have done?
3. One figure of step 5: what you expected, what you saw, and why.

**Lab 2: your design**

1. Your final network and its test accuracy.
2. The most useful change, and the diagnosis that led to it.
3. One change that did not help, and why.
4. One trap of step 2 or 3, and its consequence.

A good explanation of a modest result is better than a good result without an explanation.

**Save your notebook** (`Ctrl + S`, Mac: `Cmd + S`) before you present: the figures and the logbook are saved with it.

### Lecture 2 · Computer vision labs

*In preparation.*

### Lecture 3 · LLM labs

*In preparation.*

---

## 4. Problems and solutions

| Problem | Solution |
|---|---|
| `pixi` is not recognized, or *command not found* | Close **all** terminals and VS Code, open them again. If it still fails, restart the computer. |
| `could not find pixi.toml` | You are not in the right folder. Go to `dl_labs` (1.3). |
| `pixi run check` answers that the task `check` does not exist | You are at the root of the repository, or in another folder of it. Go to `dl_labs` (1.3). |
| `unknown field 'workspace'`, or *The lock file version is 7, but only up to…* | Your pixi is too old. Run `pixi self-update`. If this fails, run the installation command of 1.2 again, then open a new terminal. |
| `pixi install` says that your platform is not supported | The labs support Windows and Linux on Intel or AMD processors, and all Macs. On another processor (for example Windows on ARM), use Plan B. |
| `ModuleNotFoundError: No module named 'torch'` | Wrong kernel. Select the environment of `.pixi` (2.3), and check with `import sys; print(sys.executable)`. |
| The environment is not in the list of kernels | Check that you opened the **folder** `dl_labs` (2.1). Then press `Ctrl+Shift+P` (Mac: `Cmd+Shift+P`), run *Python: Select Interpreter* and choose the one in `.pixi`. If it is still missing, use `pixi run code .` (2.3). |
| VS Code asks to install `ipykernel` | Refuse: this is the wrong kernel, because `ipykernel` is already in the environment of the labs. Select the one in `.pixi` (2.3). |
| No *Select Kernel* button, or the notebook appears as plain text | The *Jupyter* extension is missing (1.1). |
| Windows: error on a DLL (`c10.dll`, `WinError 126`) with `import torch` | Close VS Code and start it with `pixi run code .` from the folder `dl_labs` (2.3). |
| `NameError: name '...' is not defined` | A previous cell was not run, or your lines are in the wrong order. Run all the cells again from the top. |
| `IndentationError` | The spaces at the start of a line are wrong. Compare with the lines around it. |
| The check does not change after a correction | Run the 🧩 cell again **before** the check cell. |
| Everything is confused | **Restart** the kernel and run the cells from the top. |
| The download of Lab 2 fails | Delete the folder `data_fashion` and try again on another network, or copy this folder from another student, next to the notebook. |

### Start again with a new environment

Delete the folder `.pixi` **inside `dl_labs`** and run `pixi install` again. Your notebooks are not modified. Do not delete the folder `.pixi` of your home folder: it contains pixi itself.

### Plan B: no installation

If nothing works, open the labs in Google Colab (a Google account is needed). All the packages are already installed.

- [Lecture 1, Lab 1 in Colab](https://colab.research.google.com/github/duchesnay/pystatsml/blob/master/dl/dl_labs/lecture1_lab1_mlp_from_scratch.ipynb)
- [Lecture 1, Lab 2 in Colab](https://colab.research.google.com/github/duchesnay/pystatsml/blob/master/dl/dl_labs/lecture1_lab2_design_modern_mlp.ipynb)

Choose **File → Save a copy in Drive** first, otherwise your work is lost when you close the page.

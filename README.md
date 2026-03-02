# 🏴‍☠️ Q-Learning Treasure Hunt

> **CDS524 Assignment 1 — Reinforcement Learning Game Design**

An autonomous AI agent learns to navigate a 10×10 maze, collect treasures, and reach the exit — using nothing but **Q-learning** and trial-and-error.

---

## 🎮 Demo

![Gameplay preview](assets/preview.png)

> 🔗 [YouTube Demo Video](#) *(add your link here)*

---

## 📖 About the Game

| Feature | Detail |
|---|---|
| Grid size | 10 × 10 |
| Treasures | 7 (gold stars, +10 each) |
| Traps | 5 (red X, −10, ends episode) |
| Exit | 1 (green door, +20) |
| All-treasure bonus | +50 |

The AI agent starts at `(1,1)` with **zero knowledge** of the map. It learns purely through rewards and penalties, improving its strategy over 800 training episodes.

---

## 🧠 Q-Learning Algorithm

**Update rule (Bellman equation):**

```
Q(s, a) ← Q(s, a) + α · [r + γ · max_a' Q(s', a') − Q(s, a)]
```

### Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate α | 0.15 |
| Discount factor γ | 0.95 |
| ε start → end | 1.0 → 0.08 |
| ε decay / episode | × 0.994 |
| Training episodes | 800 |
| Max steps / episode | 200 |

### State Space

```
state = (row, col, treasure_bitmask)
```
- `row`, `col`: agent position (0–9)
- `treasure_bitmask`: 7-bit integer — bit *i* = 1 if treasure *i* collected
- Total states: 10 × 10 × 2⁷ = **128,000**

### Reward Design

| Event | Reward |
|---|---|
| Collect treasure | +10 |
| Reach exit | +20 |
| All treasures + exit | +70 total |
| Step on trap | −10 |
| Walk into wall | −1 |
| Each step | −0.2 |
| Revisit cell (nth time) | −2 × n |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Install

```bash
git clone https://github.com/YOUR_USERNAME/qlearning-treasure-hunt.git
cd qlearning-treasure-hunt
pip install pygame numpy matplotlib
```

### Run

```bash
python treasure_hunt_v2.py
```

---

## ⌨️ Controls

| Key | Action |
|---|---|
| `SPACE` | Start training / watch AI play |
| `R` | Reset current episode |
| `S` | Save trained model |
| `L` | Load saved model |
| `ESC` | Quit |

---

## 📁 Project Structure

```
qlearning-treasure-hunt/
├── treasure_hunt_v2.py      # Main game + Q-learning agent
├── treasure_hunt_v2.pkl     # Saved Q-table (generated after training)
├── training_results_v2.png  # Training charts (generated after training)
├── Report.docx              # Assignment report
└── README.md
```

---

## 📊 Results

After 800 training episodes:

| Metric | Early (ep 1–100) | Late (ep 700–800) |
|---|---|---|
| Avg reward | −15 to +5 | +25 to +35 |
| Avg steps | ~200 (timeout) | ~70 |
| Treasures collected | 0–1 | 3–5 |
| Trap rate | ~40% | <10% |

---

## 🔧 Key Engineering Decisions

1. **Cumulative revisit penalty** — penalty scales with visit count (`-2 × n`), making loops exponentially costly and preventing the agent from learning a fixed looping policy.

2. **Loop-detection override** — if the agent visits the same state ≥ 3 times in one episode, a random action is forced, breaking deadlocks during early training.

3. **Reduced step limit (200)** — forces the agent to find shorter paths rather than wandering indefinitely.

---

## 📚 References

1. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
2. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
3. KI-cheng. (2025). QlearningTankWar. GitHub. https://github.com/KI-cheng/QlearningTankWar
4. Pygame documentation. https://www.pygame.org/docs/

---

## 📄 License

MIT

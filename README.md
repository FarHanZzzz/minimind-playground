# MiniMind Playground

**MiniMind Playground** is an interactive, single-page React + TypeScript web application where you train a real tiny character-level language model directly inside your browser using **TensorFlow.js** and chat with it live.

There is **no backend, no external model API, no API key, no fake loss curve, and no prerecorded sample outputs**. Every training step computes real categorical cross-entropy loss through TensorFlow.js automatic differentiation, and every generated reply samples one character at a time from your trained model's live probability distribution.

---

## Install & Run

```bash
# Install dependencies
npm install

# Start the development server (http://localhost:3000)
npm run dev

# Type-check the codebase
npm run lint

# Build for production
npm run build
```

---

## The Four Sections

1. **Training Lab (`#training-lab`)**
   - Choose from 4 datasets: **Tiny Shakespeare**, **Simple English Sentences**, **Bangla-English Greetings** (with full Bengali Unicode support), or **Custom Text** (up to 51,200 UTF-8 bytes / 50 KB with live UTF-8 byte & character counts and inline validation).
   - Pick an architecture (**Character-level Transformer** or **Character-level RNN**) and size (**Small** or **Medium**).
   - Start, cancel, or reset training while watching epoch/step counters, a live SVG loss chart (raw step loss + moving average), and playful status notes tied to real training progress.
   - If retraining is cancelled or fails after an earlier successful run, the previous completed model is safely preserved and clearly labeled so you can keep experimenting.

2. **Chat Playground (`#chat-playground`)**
   - Converse with your trained model in monospace as it streams one newly sampled character at a time.
   - Adjust **Temperature** (`0.2`–`1.5`, default `0.8`), **Max length** (`20`–`300` newly generated characters, default `120`), and **Seed text**.
   - Includes **Stop Generation**, **Clear conversation**, and clear out-of-vocabulary detection with one-click recovery if your seed or prompt includes characters the model never saw during training.

3. **What Just Happened? (`#explainer`)**
   - Plain-language visual explainers with inline SVG and CSS diagrams for:
     - **A. Characters Are Tokens** (`hello → h · e · l · l · o`, plus a Bengali Unicode toggle)
     - **B. Training Loss** (`Input characters → Model → Prediction → Loss`)
     - **C. Overfitting** (memorising exact lines vs learning reusable patterns)

4. **Sample Outputs (`#sample-outputs`)**
   - Three one-click buttons — **Low Temperature (~0.4)**, **Balanced (~0.8)**, and **High Temperature (~1.2)** — that each generate fresh text live from the currently trained model using the exact same generator, seed, and max-length settings as Chat Playground.

---

## Model Architectures & Size Presets

Both architectures are genuine TensorFlow.js neural networks (`src/ml/models.ts`) trained end-to-end with Adam and categorical cross-entropy:

| Architecture | Size | Hidden / Embedding Dim | Depth | Attention Heads | Context Window | Training Budget |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Character-level Transformer** | Small | 32 | 1 pre-norm block (causal self-attention + QuickGELU FFN) | 2 heads | 24 chars | 10 epochs × 16 steps (160 steps) |
| **Character-level Transformer** | Medium | 64 | 2 pre-norm blocks (causal self-attention + QuickGELU FFN) | 4 heads | 32 chars | 10 epochs × 16 steps (160 steps) |
| **Character-level RNN (GRU)** | Small | 32 | 1 GRU layer | — | 24 chars | 10 epochs × 16 steps (160 steps) |
| **Character-level RNN (GRU)** | Medium | 64 | 2 stacked GRU layers with residual skip | — | 32 chars | 10 epochs × 16 steps (160 steps) |

---

## How It Works Under the Hood

### 1. Unicode Code-Point Tokenization (`src/ml/tokenizer.ts`)
Instead of splitting strings with UTF-16 code units (which can break astral Unicode symbols) or restricting to ASCII, MiniMind splits text with `Array.from(text)` into Unicode code points. Every unique character in the chosen corpus — including spaces, newlines, punctuation, and Bengali Unicode letters and vowel signs (কার / matras) — receives an integer ID from `0` to `vocabSize - 1`.

### 2. Next-Character Prediction (`src/ml/trainer.ts`)
For each epoch, MiniMind draws stratified random starting windows across the **entire corpus** so even near-limit 50 KB custom corpora are sampled evenly. Each training window of length `T` predicts the shifted sequence of length `T` (`x[t] → y[t] = x[t+1]`), giving `batchSize × T` real next-character targets per gradient step.

### 3. Cross-Entropy Loss
The model outputs raw unnormalized scores (**logits**) over every character in its vocabulary at each position. TensorFlow.js computes `tf.losses.softmaxCrossEntropy` against the true next character and updates every trainable weight with the Adam optimizer. Lower loss means the model assigns higher probability to the actual next characters in the training corpus.

### 4. Temperature Sampling (`src/ml/generator.ts`)
During generation, MiniMind feeds the most recent `contextLength` token IDs into the model, takes the final position's logits, divides them by `temperature`, applies a numerically stable softmax, and draws one character index from the resulting probability distribution:
- **Low temperature (~0.4):** Sharpens the distribution toward the most likely next character — safer and more repetitive.
- **Balanced (~0.8):** Keeps familiar structure while allowing natural branching.
- **High temperature (~1.2):** Flattens probabilities so unlikely characters get sampled more often — surprising and frequently chaotic.

---

## Browser Performance Limits

- **100% client-side execution:** Training runs on your device using TensorFlow.js WebGL when available (automatically falling back to CPU otherwise).
- **Corpus size cap:** Custom text is capped at **51,200 UTF-8 bytes (50 KB)** so vocabulary building and browser memory stay lightweight.
- **Capped training steps:** Training runs for **160 minibatch steps** (10 epochs × 16 steps) with async yields between steps so the UI, live loss chart, and Cancel button stay responsive without freezing your browser tab.
- **Tensor disposal:** Every forward/backward step and generation step runs inside `tf.tidy(...)`, and disposed models/optimizers explicitly free GPU/WebGL memory.

---

## Why Output Quality Is Limited & Known Limitations

- **Tiny parameter budget:** With roughly 10k–120k parameters (compared to billions in modern foundation models) and a 24–32 character context window, the model has no world knowledge, long-term memory, or instruction-following training. It only learns local spelling, spacing, punctuation, and rhythm from the corpus you just fed it.
- **Overfitting on short text:** If you train on a very short custom text (for example, a few sentences), training loss will drop quickly because the model memorizes exact sequences verbatim instead of generalizing.
- **Closed character vocabulary:** A trained model only knows the exact characters present in its training text. Typing an unseen character (such as Bengali text into a Shakespeare-trained model, or emojis into an English corpus) triggers an out-of-vocabulary warning with recovery options.
- **No persistence across reloads:** Models live in browser memory for the current session and are cleared when you click **Reset** or refresh the page.

---

## Project Structure

```text
src/
├── App.tsx                     # Root state, model lifecycle, shared seed/max-length state
├── data/
│   └── corpora.ts              # Bundled Shakespeare, Simple English, and Bangla-English texts
├── ml/
│   ├── types.ts                # Shared TypeScript interfaces
│   ├── tokenizer.ts            # Unicode code-point tokenizer, UTF-8 byte validator, OOV helpers
│   ├── models.ts               # Real TF.js CharTransformerModel and CharRNNModel (GRU)
│   ├── trainer.ts              # Real next-character Adam training loop + tensor cleanup
│   └── generator.ts            # Shared autoregressive character-by-character temperature sampler
└── components/
    ├── Header.tsx              # Compact sticky header with anchor navigation
    ├── LossChart.tsx           # Interactive SVG live loss chart (raw + moving average)
    ├── TrainingLab.tsx         # Section 1: Datasets, model config, training controls & telemetry
    ├── ChatPlayground.tsx      # Section 2: Monospace streaming chat + OOV recovery
    ├── ExplainerSection.tsx    # Section 3: Plain-language SVG/CSS visual explainers
    └── SampleOutputs.tsx       # Section 4: Low / Balanced / High live temperature comparisons
```

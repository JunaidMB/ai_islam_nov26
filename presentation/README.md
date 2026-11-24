# AI & Islam Conference — Part 1 Slides

A Quarto revealjs deck for Part 1 of the talk: *How Intelligence Gets Into a Language Model*.

Content is derived from `../talk_script/training_stages_overview.md`. Images come from `../docs/images/` and `../docs/`.

## Files

| File | Purpose |
|---|---|
| `_quarto.yml` | Project + revealjs format config |
| `slides.qmd` | The deck (single-file, ~29 slides) |
| `theme/custom.scss` | Palette, fonts, and custom slide-class styling |

## Prerequisites

Install the Quarto CLI once:

```bash
brew install quarto
```

Fonts (Playfair Display + Inter) are pulled from Google Fonts at render time.

## Build

Run commands from this `presentation/` directory so the relative `../docs/...` image paths resolve.

```bash
# live preview with hot reload
quarto preview slides.qmd

# one-shot HTML render
quarto render slides.qmd

# self-contained HTML for sharing or offline use
# (inlines fonts and images — slower, larger file, no network needed to view)
quarto render slides.qmd -M embed-resources:true
```

For the conference venue, render once with `embed-resources:true` so the deck is not dependent on Wi-Fi.

## Design

- **White slides** with black text and **crimson banners** (top + bottom), sampled from `../poster.jpeg`.
- **Palette:** `#FFFFFF` white body · `#1A1410` ink text · `#7A1821` crimson banners and accents · `#B8954A` gold section numerals and author lines.
- **Headings** in Playfair Display, body in Inter.
- **NoeticThoughts** wordmark on the title slide is pure CSS typography — no logo asset needed.
- Section divider slides use a large italic gold numeral.
- Two headline equations — PRM loss and the GRPO objective — are styled with `.equation-slide.emphasise` for extra visual weight (dark hairlines above and below, enlarged type).
- Islamic intervention slides carry a crimson-italic `Islamic intervention — ` prefix in `h2::before` and crimson left-border bullets.
- All reveal.js fragment / incremental animations are disabled — every element appears immediately with the slide. If you want to re-enable them, remove the `.reveal .slides section .fragment { opacity: 1 !important; ... }` block in `theme/custom.scss`.

## Content map

29 slides, grouped as:

1. Title · outline · framing · unifying pipeline (slides 1–5)
2. **§1 Pretraining** (slides 6–9)
3. **§2 Midtraining** (slides 10–12)
4. **§3 Post-Training — SFT + PRM + GRPO + RLVR** (slides 13–20)
5. **§4 Character Training — CAI + rubrics + persona vectors** (slides 21–25)
6. **§5 Inference-Time — ICL · RAG · Agents** (slides 26–28)
7. **§6 Getting Involved** · through-line table · closing (slides 29+)

Edit `slides.qmd` to adjust pacing. Section-divider slides are cheap cuts.

---

## Adding New Slides

All slides live in `slides.qmd`. Quarto splits the file into slides at every `##` heading (level 2). To add a new slide, open `slides.qmd`, scroll to where you want the slide to appear in the sequence, and add a new `##` block.

### The minimum — a plain content slide

```markdown
## My New Slide Title

- First bullet
- Second bullet
- Third bullet
```

That's it. Save, and `quarto preview` picks it up on the next hot reload.

### Applying a style class

Any custom slide class defined in `theme/custom.scss` is applied by adding `{.classname}` immediately after the title:

```markdown
## My New Islamic Intervention Slide {.islamic-callout}

- Bullet one
- Bullet two
```

The `.islamic-callout` class automatically prepends `Islamic intervention — ` in crimson italic and gives every bullet a crimson left border.

### Available slide classes (defined in `theme/custom.scss`)

| Class | What it does | Use for |
|---|---|---|
| `.title-slide-custom` | Centred layout with NoeticThoughts wordmark and large display title | The opening title slide only |
| `.section-outline` | Gold-italic numbered list | The deck's outline slide |
| `.section-divider` | Big italic gold section numeral + large section title | Divider between sections (§1, §2, …) |
| `.pipeline-slide` | Full-width centred image with italic crimson caption | Big pipeline diagrams |
| `.two-col-img` | Two-column grid, image + content side by side | Image + equation, image + bullets |
| `.three-col` | Three-column grid with italic crimson column headings | ICL · RAG · Agents style comparisons |
| `.equation-slide` | Enlarges displayed math blocks | Any slide centred on an equation |
| `.equation-slide .emphasise` | Further enlarges math + adds hairlines above and below | The two headline equations (PRM, GRPO objective) |
| `.islamic-callout` | Prepends `Islamic intervention — ` in italic crimson; crimson left-border bullets | The six `Islamic intervention` slides |
| `.injection-callout` | Styles a blockquote as a gold-tinted italic pullout | "What gets injected at this stage" callouts |
| `.closing` | Centred layout with large italic crimson tease line | Final slide |

Classes can be combined:

```markdown
## My Equation Slide {.equation-slide .emphasise}

$$f(x) = e^{-x^2}$$
```

### Adding a section divider

Section dividers use a different pattern — a level-1 heading (`#`) with no title text, carrying the class, and the big numeral inside a `::: {.section-number}` block:

```markdown
# {.section-divider}

::: {.section-number}
7
:::

## My Seventh Section Title
```

### Equations

Inline: `$f(x) = x^2$`  → $f(x) = x^2$.
Display: `$$f(x) = x^2$$` → centred on its own line.

Everything renders via MathJax. Use `.equation-slide` on the slide title to enlarge the displayed math, or `.equation-slide .emphasise` for the extra-large treatment.

### Images

Images in the deck live at paths relative to this `presentation/` directory. Existing slides reference the project's shared asset directories at `../docs/images/` and `../docs/`:

```markdown
![](../docs/images/pretraining_and_midtraining.png)
```

To include a new image, drop the file somewhere discoverable (e.g. `../docs/images/my_new_diagram.png`) and reference it by relative path. Do *not* copy images into `presentation/` — keep a single source of truth.

### Two-column layouts

Use Quarto's `:::` block syntax inside a `{.two-col-img}` slide:

```markdown
## My Two-Column Slide {.two-col-img}

![](../docs/images/some_diagram.png)

::: {}
Right-column content. Can be bullets, a paragraph, or an equation.
:::
```

The first element (image) goes in the left column; the `::: {}` block becomes the right column.

### Three-column layouts

```markdown
## Three Things Side By Side

::: {.three-col}

::: {}
### Column One
- Bullet
- Bullet
:::

::: {}
### Column Two
- Bullet
:::

::: {}
### Column Three
- Bullet
:::

:::
```

Each `### Heading` inside `.three-col` is styled as italic crimson with a hairline underline.

### Inline accent spans

Use these inline for small accents in a heading or body text:

- `[Gets Into]{.italic-crimson}` — italic crimson accent (dominant accent on white)
- `[some phrase]{.gold-italic}` — italic gold accent (subtle)

### Adding a new *section* of the talk

A new talk section is three slides in sequence:

1. **Section-divider slide** with the numeral and section title (see pattern above).
2. **One or more content slides** — mechanics, equations, diagrams, examples.
3. **An Islamic-intervention slide** using `{.islamic-callout}`.

Then update the outline slide near the top of `slides.qmd` and the through-line table near the end so the new section appears in both.

### Reordering slides

Slides are read top-to-bottom in `slides.qmd`. Cut the `##` block and paste it at the new position.

### Live preview workflow

```bash
quarto preview slides.qmd
```

Open the local URL it prints (usually `http://localhost:4200`). Any save to `slides.qmd` or `theme/custom.scss` hot-reloads the deck in the browser within a second or two. Use this for iterating on styling and content.

### Tip — pacing

At ~1 minute per slide, a 30-minute talk comfortably absorbs 25–28 content slides plus 4–5 section dividers. If pacing is tight, section dividers and the outline slide are the cheapest to cut.

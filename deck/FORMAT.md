# Deck workflow

`deck/slides.md` is where the author (you) writes the content of every slide. Claude turns it into the deck artifact (`deck/index.html`, published as its own artifact). There is no fixed layout: describe what a slide should look like in words, and Claude builds it.

## Source file
- Slides are separated by a line containing only `---`.
- Within a slide, write whatever is needed: a title, bullets, equations, tables, numbers, the description of a figure, a layout request ("two columns, equation on the left, figure on the right"). Optional `key: value` lines at the top of a slide help but are not required:
  - `id:` short unique name, used in comments and the changelog
  - `section:` label shown in the top bar and the outline
  - `title:` slide title
  - `status:` `draft`, `final` or `skip` (a `skip` slide is not rendered)
  - `detail:` content for the backup panel that opens with the Down arrow (derivations, tables, variants). Anything under `detail:` is rendered there.
  - `source:` run folder or job id, printed in the footer of the slide
- Math is LaTeX: `$...$` inline, `$$...$$` display.
- Figures not made yet: write `figure (todo): <what it shows: axes, series, message>`. Claude draws a labelled placeholder.

## Ownership
- The content is yours. Claude fixes only typos, a symbol that contradicts `docs/math.md` or `docs/method.md`, or a number that disagrees with its run folder, and lists each fix in `deck/CHANGELOG.md` (slide id, before, after).
- Anything bigger is a comment: a blockquote line `> [CLAUDE] ...` under the slide. It never appears on a slide. You resolve it and delete the line.
- Claude never merges, splits or reorders slides on its own.
- When the layout is unclear, Claude renders its best guess and leaves a comment saying what it assumed.
- A slide that holds more than fits is not shrunk or trimmed: Claude flags it in a comment.

## Results and sources
- Every number that comes from a run needs its run folder (`source:` on the slide, or inline). Claude checks it against the local copy of `logs/` and flags missing folders and stale values.
- Hyperparameters can be pointed to the run's `info.txt` instead of retyped.

## Output
- Visual template: white background, blue ramp, Source Serif 4 titles, IBM Plex Sans text. Fixed by the artifact, not by the markdown.
- Keys: Right / Space next, Left back, Down opens the detail panel, Up closes it, `O` outline, Home / End first / last, `F` fullscreen. The slide number is kept in the URL (`#3`).
- After each update Claude reports which slide ids changed.

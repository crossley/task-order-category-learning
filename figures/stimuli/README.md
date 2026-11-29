# Study stimuli

`1.png` to `16.png` are the 16 stimuli used in the experiment (360 x 360 px),
converted losslessly from the original BMP files in the GitHub repository
`crossley/fleming_cat_exp_archive`, folder `img/binary/`.

Feature coding for image `i` (with `k = i - 1`):

- bit 0 = number (0 one, 1 two)
- bit 1 = size (0 large, 1 small)
- bit 2 = colour (0 blue, 1 yellow)
- bit 3 = shape (0 circle, 1 square)

For example, `1.png` is one large blue circle, `4.png` is two small blue
circles, and `16.png` is two small yellow squares.

Used by `code/05_figures.py` (Figure 1).

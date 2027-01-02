# SPDX-License-Identifier: LGPL-3.0-or-later
"""Draw the README pipeline. Both layouts use the same sample and artwork."""

from math import exp

# A 9 x 9 scalar image and its 11 finite H1 intervals. These are the
# birth/death columns of compute_ph(image, filtration="T", maxdim=1).
IMAGE = (
    (66, 50, 30, 40,  7, 67,  8, 63, 12),
    (19, 74, 18,  5, 62, 28, 48, 44, 22),
    (76, 27, 53,  9, 26, 15, 79, 39, 49),
    (52, 78, 29, 69, 64, 60, 16, 35, 24),
    (73, 71, 34, 57, 75, 51, 17, 31, 42),
    (32,  3,  6, 65, 46, 21, 38, 41, 70),
    (10, 25, 11, 36, 14,  4, 72,  1, 37),
    (68, 13, 54, 45, 20, 56, 81, 77, 47),
    (55, 61,  2, 80, 43, 58, 59, 23, 33),
)
PAIRS = ((71, 78), (64, 69), (59, 81), (57, 65), (50, 74), (45, 54),
         (44, 79), (36, 75), (29, 53), (28, 62), (13, 25))


def persistence_image():
    # One H1 persistence image: 12 x 12 samples in birth/lifetime space,
    # sigma = 5 and weight = lifetime. The strip sums each birth column.
    return [[sum((d - b) * exp(-((x - b)**2 + (y - (d - b))**2) / 50)
                 for b, d in PAIRS) for x in range(0, 89, 8)]
            for y in range(0, 56, 5)]


def raster(values):
    """Use one path per shade, with one unit square per sample."""
    peak = max(map(max, values))
    colors = [[] for _ in range(8)]
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            shade = round(7 * value / peak)
            colors[shade].append(f"M{j} {i}h1v1h-1Z")
    return "\n".join(f'<path class="c{k}" d="{"".join(cells)}"/>'
                     for k, cells in enumerate(colors) if cells)


def level(t):
    """Closed squares that have entered the T-construction at threshold t."""
    cells = "".join(f"M{j} {i}h1v1h-1Z" for i, row in enumerate(IMAGE)
                    for j, v in enumerate(row) if v <= t)
    return f'<use href="#board"/><path class="active" d="{cells}"/><use href="#grid"/>'


def diagram():
    # Each unit is two SVG pixels. The axis directions agree with the README.
    dots = "".join(f'<circle cx="{2*b}" cy="{-2*d}" r="6"/>' for b, d in PAIRS)
    return f"""
  <g transform="translate(-65 76)">
    <path class="grid" d="M0 -44h176M0 -88h176M0 -132h176M0 -176h176M44 0v-176M88 0v-176M132 0v-176M176 0v-176"/>
    <path class="diagonal" d="M0 0L176 -176"/>
    <path class="axis" d="M0 -181V0H181"/>
    <text class="axis-label" x="88" y="31">Birth</text>
    <text class="axis-label" transform="translate(-17 -88)rotate(-90)">Death</text>
    <g class="points">{dots}</g>
  </g>"""


def network():
    layers = [(0, (-31, 0, 31)), (52, (-46, -15, 15, 46)), (103, (-23, 23)), (151, (0,))]
    edges = "".join(f"M{x} {y}L{u} {v}" for (x, ys), (u, vs) in zip(layers, layers[1:])
                    for y in ys for v in vs)
    nodes = "".join(f'<circle cx="{x}" cy="{y}" r="8.5"/>' for x, ys in layers[:-1] for y in ys)
    return f"""
    <path class="edges" d="{edges}"/>
    <g class="nodes">{nodes}</g>
    <circle class="loss" cx="151" r="10"/>"""


STYLE = """
  text { text-anchor: middle; font: 500 20px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #102746 }
  .head { font-size: 25px; font-weight: 650; letter-spacing: -.6px }
  .sub { fill: #304e74; font-size: 21px }
  .axis-label { font-size: 20px; fill: #314d71 }
  .dim { font-weight: 700; fill: #1356d4 }
  .paper { fill: #f6f9fd }
  .panel { fill: #e8f1ff }
  .tick { fill: #48668d; font: italic 26px Georgia, serif }
  .labels text { text-anchor: start }
  .ink, .axis, .edges, .thin, .diagonal, .grid, .return, .chart, .arrow, .wave { fill: none; stroke-linecap: round; stroke-linejoin: round }
  .thin { stroke: #9bafcb; stroke-width: 1.45 }
  .diagonal { stroke: #859fbf; stroke-width: 2.3 }
  .axis, .ink { stroke: #314d71; stroke-width: 2.7 }
  .grid { stroke: #d5e1f0; stroke-width: 1.5 }
  .arrow { stroke: #2259bc; stroke-width: 4.5 }
  .hot { fill: #bb420f; font-size: 22px; font-weight: 600 }
  .return { stroke: #e35719; stroke-width: 4.5 }
  .loss { fill: #f26527; stroke: #b53706; stroke-width: 2 }
  .wave { stroke: #1459e5; stroke-width: 3.5 }
  .c0 { fill: #e6eef9 } .c1 { fill: #cfe6ff } .c2 { fill: #93d7f6 } .c3 { fill: #50beec }
  .c4 { fill: #2a99fc } .c5 { fill: #2467ee } .c6 { fill: #1b48c1 } .c7 { fill: #112f82 }
  .active { fill: #2863ed }
  .board { fill: #dce8f6; stroke: #b8cde8; stroke-width: .15 }
  .lattice { fill: none; stroke: #f6f9fd; stroke-width: .078 }
  .voxel { stroke: #f6f9fd; stroke-width: 1.25; stroke-linejoin: round }
  .edges { stroke: #7999bf; stroke-width: 2 }
  .nodes { fill: #d2e7ff; stroke: #1851bb; stroke-width: 3.5 }
  .points { fill: #195ce7; stroke: #f6f9fd; stroke-width: 1.6 }
  .chart { stroke: #1f59c9; stroke-width: 3.5 }
  @media (prefers-color-scheme: dark) {
    .paper { fill: #102038 }
    .panel { fill: #1a3251 }
    .tick { fill: #a7c5e5 }
    text { fill: #f1f6ff }
    .axis-label, .sub { fill: #c0d4ed }
    .dim { fill: #7cb8ff }
    .axis, .ink, .arrow { stroke: #b1d3fe }
    .grid { stroke: #284467 }
    .points { fill: #6fc6ff; stroke: #102038 }
    .chart, .wave { stroke: #8ad7ff }
    .nodes { fill: #245cbc; stroke: #85c7ff }
    .edges { stroke: #6c97c9 }
    .lattice, .voxel { stroke: #102038 }
    .hot { fill: #ffac78 }
    .return { stroke: #ff854a }
    .loss { fill: #ff854a; stroke: #ffd0b0 }
    .active { fill: #599fff }
    .board { fill: #284364; stroke: #698bb3 }
    .c0 { fill: #294566 } .c1 { fill: #204686 } .c2 { fill: #2554b5 } .c3 { fill: #2c6ee3 }
    .c4 { fill: #348dfd } .c5 { fill: #49b7ff } .c6 { fill: #7dddff } .c7 { fill: #c1f5ff }
  }
"""


def art():
    """Shared SVG symbols. Show higher lifetimes at the top of the heatmap."""
    pi = persistence_image()
    grid = "".join(f"M{i} 0v9M0 {i}h9" for i in range(1, 9))
    return f"""
  <g id="signal">
    <path class="thin" d="M-40 0H40"/>
    <path class="wave" d="M-40 1l6 -6 7 16 5 -11 7 1 6 -23 7 42 6 -15 6 -1 6 -12 6 17 6 -8 5 -1 5 -6"/>
  </g>
  <g id="image" transform="translate(-27 -27)scale(6)">
    {raster(IMAGE)}
  </g>
  <g id="cube" class="voxel">
    <path class="c6" d="M0 1L-29 -14V15L0 30Z"/>
    <path class="c5" d="M0 1L29 -14V15L0 30Z"/>
    <path class="c3" d="M-29 -14L0 -29L29 -14L0 1Z"/>
    <path fill="none" d="M-19 -19l29 15v29M-10 -24l29 15v29M19 -19l-29 15v29M10 -24l-29 15v29M-29 -4L0 11 29 -4M-29 5L0 20 29 5"/>
  </g>
  <g id="movie">
    <g transform="translate(-30 -6)scale(.53)">
      <use href="#cube" opacity=".65"/>
      <path class="c7" d="M-19 -9l10 -5 10 5-10 5Z"/>
    </g>
    <g transform="translate(0 -6)scale(.53)">
      <use href="#cube" opacity=".85"/>
      <path class="c7" d="M-10 -14l10 -5 10 5-10 5Z"/>
    </g>
    <g transform="translate(30 -6)scale(.53)">
      <use href="#cube"/>
      <path class="c7" d="M-1 -19l10 -5 10 5-10 5Z"/>
    </g>
    <path class="axis" d="M-39 21H39m-7 -6 7 6-7 6"/>
  </g>
  <rect id="board" width="9" height="9" class="board"/>
  <path id="grid" class="lattice" d="{grid}"/>
  <g id="layers">
    <path class="thin" d="M-66 -85V85M90 -85V85" stroke-dasharray="4 6"/>
    <g transform="matrix(8.7 4.35 -8.7 4.35 12 -124)">{level(18)}</g>
    <g transform="matrix(8.7 4.35 -8.7 4.35 12 -39)">{level(39)}</g>
    <g transform="matrix(8.7 4.35 -8.7 4.35 12 46)">{level(75)}</g>
    <text x="-86" y="-79" class="tick">t</text>
    <path class="axis" d="M-86 -62V86m-7 -9 7 9 7 -9"/>
  </g>
  <g id="ph">{diagram()}</g>
  <g id="features">
    <g transform="translate(-78 -112)scale(13)" class="voxel" style="stroke-width:.07">
      {raster(pi[::-1])}
    </g>
    <path class="axis" d="M0 55v23m-7 -8 7 8 7 -8"/>
    <g class="voxel" style="stroke-width:.08" transform="translate(-78 89)scale(13 21)">
      {raster([list(map(sum, zip(*pi)))])}
    </g>
    <path class="ink" d="M-83 84h-5v31h5M83 84h5v31h-5"/>
  </g>
  <g id="stats">
    <path class="c3" d="M-80 0h13v-12h-13zM-64 0h13v-24h-13zM-48 0h13v-51h-13zM-32 0h13v-70h-13zM-16 0h13v-54h-13zM0 0h13v-57h-13zM16 0h13v-31h-13zM32 0h13v-17h-13zM48 0h13v-19h-13zM64 0h13v-7h-13z"/>
    <path class="chart" d="M-82 -4C-57 -7 -50 -65 -20 -65S19 -30 41 -22 70 -11 84 -5"/>
    <path class="axis" d="M-84 0H84"/>
  </g>
  <g id="net">{network()}</g>
  <path id="arrow" class="arrow" d="M-16 0H16M6 -10 16 0 6 10"/>
"""


def wide():
    return """
  <rect class="panel" x="15" y="14" width="280" height="355" rx="18"/>
  <text class="head" x="155" y="45">Input data</text>
  <use href="#signal" x="69" y="98"/>
  <use href="#image" x="69" y="167"/>
  <use href="#cube" x="69" y="241"/>
  <use href="#movie" x="69" y="317"/>
  <g class="labels">
    <text x="126" y="105"><tspan class="dim">1D</tspan> Time series</text>
    <text x="126" y="174"><tspan class="dim">2D</tspan> Image</text>
    <text x="126" y="248"><tspan class="dim">3D</tspan> Volume</text>
    <text x="126" y="312"><tspan class="dim">4D</tspan> Time-varying</text>
    <text x="159" y="338">volume</text>
  </g>
  <use href="#arrow" x="303" y="201"/>
  <text class="head" x="429" y="45">Cubical filtration</text>
  <use href="#layers" x="429" y="195"/>
  <text class="sub" x="429" y="355">Increasing threshold</text>
  <use href="#arrow" x="542" y="201"/>
  <text class="head" x="676" y="45">Persistent homology</text>
  <use href="#ph" x="669" y="195"/>
  <text class="sub" x="676" y="355">Persistence diagram</text>
  <use href="#arrow" x="808" y="201"/>
  <text class="head" x="928" y="45">Vectorization</text>
  <use href="#features" x="928" y="195"/>
  <text class="sub" x="928" y="355">Feature vector</text>
  <text class="head" x="1182" y="45">Applications</text>
  <path class="arrow" d="M1021 201h26M1047 201V123q0 -14 14 -14h23m-10 -10 10 10-10 10M1047 201v52q0 14 14 14h23m-10 -10 10 10-10 10"/>
  <use href="#stats" x="1182" y="144"/>
  <text class="sub" x="1182" y="177">Statistics</text>
  <path class="return" d="M1257 267V391Q1257 414 1234 414H848m12 -11 -12 11 12 11M452 414H178Q155 414 155 391V369m-10 11 10 -11 10 11"/>
  <use href="#net" x="1106" y="267"/>
  <text class="hot" x="1257" y="240">Loss</text>
  <text class="sub" x="1157" y="355">Machine learning</text>
  <text class="hot" x="650" y="422">Backpropagation with PyTorch</text>
"""


def narrow():
    return """
  <rect class="panel" x="14" y="13" width="554" height="185" rx="18"/>
  <text class="head" x="291" y="44">Input data</text>
  <use href="#signal" x="87" y="86"/>
  <use href="#image" x="218" y="86"/>
  <use href="#cube" x="350" y="86"/>
  <use href="#movie" x="490" y="86"/>
  <text class="dim" x="87" y="137">1D</text>
  <text class="dim" x="218" y="137">2D</text>
  <text class="dim" x="350" y="137">3D</text>
  <text class="dim" x="490" y="137">4D</text>
  <text x="87" y="163">Time series</text>
  <text x="218" y="163">Image</text>
  <text x="350" y="163">Volume</text>
  <text x="490" y="163">Time-varying</text>
  <text x="490" y="186">volume</text>
  <use href="#arrow" transform="translate(173 218)rotate(90)"/>
  <text class="head" x="173" y="268">Cubical filtration</text>
  <use href="#layers" x="173" y="411"/>
  <text class="sub" x="173" y="566">Increasing threshold</text>
  <use href="#arrow" x="293" y="414"/>
  <text class="head" x="442" y="268">Persistent homology</text>
  <use href="#ph" x="435" y="411"/>
  <text class="sub" x="442" y="566">Persistence diagram</text>
  <use href="#arrow" transform="translate(442 602)rotate(90)"/>
  <text class="head" x="442" y="652">Vectorization</text>
  <use href="#features" x="442" y="792"/>
  <text class="sub" x="442" y="942">Feature vector</text>
  <text class="head" x="173" y="652">Applications</text>
  <path class="arrow" d="M344 793H312M312 793V725q0 -14 -14 -14h-23m10 -10 -10 10 10 10M312 793v52q0 14 -14 14h-23m10 -10 -10 10 10 10"/>
  <use href="#stats" x="173" y="746"/>
  <text class="sub" x="173" y="777">Statistics</text>
  <path class="return" d="M104 859H57Q33 859 33 835V719m-10 11 10 -11 10 11M33 350V201m-10 11 10 -11 10 11"/>
  <use href="#net" transform="translate(255 859)scale(-1 1)"/>
  <text class="hot" x="104" y="896">Loss</text>
  <text class="sub" x="173" y="942">Machine learning</text>
  <text class="hot" transform="translate(40 535)rotate(-90)">Backpropagation with PyTorch</text>
"""


def pipeline(mobile=False):
    """Use a horizontal flow on wide screens and turn the path on phones."""
    width, height = (582, 970) if mobile else (1300, 456)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
  <!-- Generated from pages/pipeline.py by pages/figure.py. -->
  <title id="title">CubicalRipser pipeline</title>
  <desc id="desc">Input data can be a 1D time series, 2D image, 3D volume or 4D time-varying volume.
    A rising threshold defines a cubical filtration. Persistent homology records births and deaths
    in a persistence diagram. Summing the columns of a persistence image produces features for
    statistics or machine learning. PyTorch can propagate loss gradients back to the input.</desc>
  <style>{STYLE}  </style>
  <defs>{art()}  </defs>
  <rect class="paper" width="{width}" height="{height}" rx="24"/>
{narrow() if mobile else wide()}</svg>
"""

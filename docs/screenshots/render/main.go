// Command render draws a terminal screen, as captured by
// "tmux capture-pane -e -p", as a PNG.
//
//	render regular.ttf bold.ttf <screen.ansi >screen.png
//
// It is a module of its own, so the app does not depend on what it needs.
package main

import (
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"io"
	"log"
	"os"
	"strconv"
	"strings"

	"golang.org/x/image/font"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
)

const (
	size = 20
	pad  = 24
)

var (
	background = rgb(0x16161e)
	foreground = rgb(0xcdd0da)
	palette    = [16]color.RGBA{
		rgb(0x2a2b36), rgb(0xf0687c), rgb(0x7fc98f), rgb(0xe5c07b), rgb(0x7aa2f7), rgb(0xbb9af7), rgb(0x5cc8d7), rgb(0xcdd0da),
		rgb(0x8087a0), rgb(0xff8a98), rgb(0x9ae0a8), rgb(0xf5d793), rgb(0x9dbcff), rgb(0xd0b5ff), rgb(0x85dfeb), rgb(0xffffff),
	}
)

func rgb(v uint32) color.RGBA { return color.RGBA{uint8(v >> 16), uint8(v >> 8), uint8(v), 255} }

type style struct {
	fg, bg        color.RGBA
	bold, reverse bool
}

// apply reads the numbers of one "ESC [ … m".
func (s *style) apply(codes string) {
	ps := strings.Split(codes, ";")
	num := func(i int) int {
		if i >= len(ps) {
			return 0
		}
		n, _ := strconv.Atoi(ps[i])
		return n
	}
	for i := 0; i < len(ps); i++ {
		switch n := num(i); {
		case n == 0:
			*s = style{fg: foreground, bg: background}
		case n == 1:
			s.bold = true
		case n == 7:
			s.reverse = true
		case n == 22:
			s.bold = false
		case n == 27:
			s.reverse = false
		case n >= 30 && n <= 37:
			s.fg = palette[n-30]
		case n >= 90 && n <= 97:
			s.fg = palette[n-90+8]
		case n == 39:
			s.fg = foreground
		case n >= 40 && n <= 47:
			s.bg = palette[n-40]
		case n == 49:
			s.bg = background
		case n == 38 || n == 48:
			c := foreground
			if num(i+1) == 2 {
				c = color.RGBA{uint8(num(i + 2)), uint8(num(i + 3)), uint8(num(i + 4)), 255}
				i += 4
			} else {
				if p := num(i + 2); p < 16 {
					c = palette[p]
				}
				i += 2
			}
			if n == 38 {
				s.fg = c
			} else {
				s.bg = c
			}
		}
	}
}

type cell struct {
	r rune
	style
}

func parse(text string) (rows [][]cell, width int) {
	st := style{fg: foreground, bg: background}
	for _, line := range strings.Split(strings.TrimRight(text, "\n"), "\n") {
		var row []cell
		for rest := line; rest != ""; {
			if strings.HasPrefix(rest, "\x1b[") {
				if end := strings.IndexByte(rest, 'm'); end > 0 {
					st.apply(rest[2:end])
					rest = rest[end+1:]
					continue
				}
			}
			r := []rune(rest)[0]
			rest = rest[len(string(r)):]
			row = append(row, cell{r, st})
		}
		rows, width = append(rows, row), max(width, len(row))
	}
	return rows, width
}

// block returns the part of the cell a block element fills, in eighths.
func block(r rune) (x1, y0 int, ok bool) {
	switch {
	case r >= '▁' && r <= '█':
		return 8, 8 - int(r-'▁'+1), true
	case r >= '▉' && r <= '▏':
		return 8 - int(r-'█'), 0, true
	}
	return 0, 0, false
}

func face(path string) font.Face {
	b, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	f, err := opentype.Parse(b)
	if err != nil {
		log.Fatal(err)
	}
	fc, err := opentype.NewFace(f, &opentype.FaceOptions{Size: size, DPI: 72, Hinting: font.HintingFull})
	if err != nil {
		log.Fatal(err)
	}
	return fc
}

func main() {
	if len(os.Args) != 3 {
		log.Fatal("usage: render regular.ttf bold.ttf <screen.ansi >screen.png")
	}
	regular, bold := face(os.Args[1]), face(os.Args[2])
	in, err := io.ReadAll(os.Stdin)
	if err != nil {
		log.Fatal(err)
	}
	rows, width := parse(string(in))
	adv, _ := regular.GlyphAdvance('M')
	m := regular.Metrics()
	w, h, base := adv.Round(), (m.Ascent + m.Descent).Round(), m.Ascent.Round()

	img := image.NewRGBA(image.Rect(0, 0, width*w+2*pad, len(rows)*h+2*pad))
	draw.Draw(img, img.Bounds(), image.NewUniform(background), image.Point{}, draw.Src)
	fill := func(x0, y0, x1, y1 int, c color.RGBA) {
		draw.Draw(img, image.Rect(x0, y0, x1, y1), image.NewUniform(c), image.Point{}, draw.Src)
	}
	for y, row := range rows {
		for x, c := range row {
			px, py := pad+x*w, pad+y*h
			if c.reverse {
				c.fg, c.bg = c.bg, c.fg
			}
			if c.bg != background {
				fill(px, py, px+w, py+h, c.bg)
			}
			if x1, y0, ok := block(c.r); ok {
				fill(px, py+y0*h/8, px+x1*w/8, py+h, c.fg)
				continue
			}
			if c.r == '░' {
				mix := func(a, b uint8) uint8 { return uint8((int(a) + 3*int(b)) / 4) }
				fill(px, py, px+w, py+h, color.RGBA{mix(c.fg.R, c.bg.R), mix(c.fg.G, c.bg.G), mix(c.fg.B, c.bg.B), 255})
				continue
			}
			f := regular
			if c.bold {
				f = bold
			}
			if _, ok := f.GlyphAdvance(c.r); !ok {
				log.Fatalf("the font has no %q", c.r)
			}
			d := font.Drawer{Dst: img, Src: image.NewUniform(c.fg), Face: f, Dot: fixed.P(px, py+base)}
			d.DrawString(string(c.r))
			if c.r == '│' { // close the gap to the next row
				for _, dy := range []int{-2, 2} {
					d.Dot = fixed.P(px, py+base+dy)
					d.DrawString("│")
				}
			}
		}
	}
	enc := png.Encoder{CompressionLevel: png.BestCompression}
	if err := enc.Encode(os.Stdout, img); err != nil {
		log.Fatal(err)
	}
}

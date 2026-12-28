package ui

import (
	"strings"

	"github.com/charmbracelet/x/ansi"
)

// ─── Layout knobs ──────────────────────────────────────────────────────────
// Everything that shapes the screen is here. Change a value, rebuild, look.

const (
	// Width of the left column in normal mode: a share of the screen,
	// clamped between leftMin and leftMax columns.
	leftRatio = 0.34
	leftMin   = 34
	leftMax   = 52

	// Narrowest useful main panel. Below leftMin+mainMin columns, or
	// fullBelowH rows, the screen switches to full mode on its own.
	mainMin    = 40
	fullBelowH = 18

	// Content lines (without borders) of the left panels. Installed takes
	// whatever the others leave.
	machineLines        = 3
	runtimesMax         = 5  // unfocused Runtimes shows at most this many
	tasksMax            = 3  // unfocused Tasks shows at most this many
	catalogLines        = 6  // Catalog while another panel is focused
	catalogFocusedLines = 12 // Catalog while focused; 0 = all it can get
	minListLines        = 1  // a list never shrinks below this
)

// panelOrder is the top-to-bottom order of the left column. The numbers
// shown in titles (and the keys 1–5) follow this order.
var panelOrder = []panelID{pMachine, pRuntimes, pInstalled, pCatalog, pTasks}

// ───────────────────────────────────────────────────────────────────────────

// screenMode is cycled with + and _.
type screenMode int

const (
	modeNormal screenMode = iota
	modeHalf              // the focused side takes half the width
	modeFull              // only the focused side is shown
)

func (m screenMode) String() string {
	return [...]string{"normal", "half", "full"}[m]
}

type rect struct{ x, y, w, h int }

func (r rect) contains(x, y int) bool {
	return x >= r.x && x < r.x+r.w && y >= r.y && y < r.y+r.h
}

// layout is where everything goes on screen.
type layout struct {
	mode   screenMode // effective mode, after automatic full mode
	left   rect
	main   rect
	panels map[panelID]rect // empty rect: not shown
}

// effectiveMode applies automatic full mode on small screens.
func (a *App) effectiveMode() screenMode {
	if a.width < leftMin+mainMin || a.height < fullBelowH {
		return modeFull
	}
	return a.mode
}

func (a *App) computeLayout() layout {
	W, H := a.width, max(1, a.height-1) // the last line is the status bar
	l := layout{mode: a.effectiveMode(), panels: map[panelID]rect{}}

	leftW := 0
	switch l.mode {
	case modeNormal:
		leftW = min(leftMax, max(leftMin, int(float64(W)*leftRatio)))
		leftW = min(leftW, W-mainMin)
	case modeHalf:
		leftW = W / 2
	case modeFull:
		if a.focus == focusLeft {
			leftW = W
		}
	}
	l.left = rect{0, 0, leftW, H}
	l.main = rect{leftW, 0, W - leftW, H}
	if leftW == 0 {
		return l
	}

	heights := a.panelHeights(H)
	y := 0
	for _, id := range panelOrder {
		h := heights[id]
		l.panels[id] = rect{0, y, leftW, h}
		y += h
	}
	return l
}

// panelHeights shares H lines among the left panels. Fixed panels take what
// they need (capped unless focused), Catalog takes catalogLines (more while
// focused) and Installed fills the rest. On short screens unfocused panels
// collapse to a single title line.
func (a *App) panelHeights(H int) map[panelID]int {
	want := map[panelID]int{
		pMachine:   machineLines,
		pRuntimes:  max(1, len(a.runtimeItems())),
		pInstalled: max(minListLines, len(a.listRows(pInstalled))),
		pCatalog:   max(minListLines, len(a.catalogItems())),
		pTasks:     max(1, len(a.st.Tasks)),
	}
	capped := map[panelID]int{pMachine: machineLines, pRuntimes: runtimesMax, pTasks: tasksMax}
	isList := func(id panelID) bool { return id == pInstalled || id == pCatalog }

	collapsed := map[panelID]bool{}
	for attempt := 0; attempt < 3; attempt++ {
		h := map[panelID]int{}
		used := 0
		for _, id := range panelOrder {
			if isList(id) {
				continue
			}
			switch {
			case collapsed[id]:
				h[id] = 1
			case id == a.panel:
				h[id] = want[id] + 2
			default:
				h[id] = min(want[id], capped[id]) + 2
			}
			used += h[id]
		}

		rest := H - used
		catCap := catalogLines
		if a.panel == pCatalog {
			catCap = catalogFocusedLines
			if catCap == 0 {
				catCap = H
			}
		}
		switch {
		case collapsed[pInstalled] && a.panel != pInstalled:
			h[pInstalled], h[pCatalog] = 1, rest-1
		case collapsed[pCatalog] && a.panel != pCatalog:
			h[pCatalog], h[pInstalled] = 1, rest-1
		default:
			// Installed keeps its models visible unless Catalog has focus.
			instNeed := minListLines + 2
			if a.panel != pCatalog {
				instNeed = max(instNeed, min(want[pInstalled]+2, rest-(minListLines+2)))
			}
			h[pCatalog] = min(want[pCatalog], catCap) + 2
			h[pCatalog] = max(minListLines+2, min(h[pCatalog], rest-instNeed))
			h[pInstalled] = rest - h[pCatalog]
		}

		if h[pInstalled] >= 1 && h[pCatalog] >= 1 &&
			(h[pInstalled] >= minListLines+2 || collapsed[pInstalled]) &&
			(h[pCatalog] >= minListLines+2 || collapsed[pCatalog]) {
			return h
		}
		// Not enough room: collapse more, least important first.
		switch attempt {
		case 0:
			for _, id := range []panelID{pTasks, pRuntimes, pMachine} {
				if id != a.panel {
					collapsed[id] = true
				}
			}
		case 1:
			for _, id := range []panelID{pInstalled, pCatalog} {
				if id != a.panel {
					collapsed[id] = true
				}
			}
		}
	}
	// Hopeless: give everything to the focused panel.
	h := map[panelID]int{}
	used := 0
	for _, id := range panelOrder {
		if id != a.panel {
			h[id] = 1
			used++
		}
	}
	h[a.panel] = max(1, H-used)
	return h
}

// renderBox draws a rounded box w×h with title in the top border and an
// optional footer in the bottom border. h == 1 draws a collapsed title line.
func renderBox(title string, lines []string, w, h int, focused bool, footer string) []string {
	st := sBorder
	if focused {
		st = sBorderOn
	}
	if w < 4 {
		return make([]string, h)
	}
	title = truncate(title, max(1, w-6))
	if h <= 1 {
		fill := w - 3 - ansi.StringWidth(title)
		return []string{st.Render("─ ") + title + st.Render(" "+strings.Repeat("─", max(0, fill)))}
	}

	out := make([]string, 0, h)
	topFill := w - 5 - ansi.StringWidth(title)
	out = append(out, st.Render("╭─ ")+title+st.Render(" "+strings.Repeat("─", max(0, topFill))+"╮"))
	inner := w - 4
	for i := 0; i < h-2; i++ {
		line := ""
		if i < len(lines) {
			line = lines[i]
		}
		out = append(out, st.Render("│")+" "+fitWidth(line, inner)+" "+st.Render("│"))
	}
	footer = truncate(footer, max(0, w-6))
	bottomFill := w - 2 - ansi.StringWidth(footer)
	if footer != "" {
		bottomFill -= 2
		out = append(out, st.Render("╰"+strings.Repeat("─", max(0, bottomFill)))+" "+footer+" "+st.Render("╯"))
	} else {
		out = append(out, st.Render("╰"+strings.Repeat("─", max(0, bottomFill))+"╯"))
	}
	return out
}

// tabSep is what stands between the tabs of a box w wide: less when they
// would not all fit.
func tabSep(tabs []string, w int) string {
	if ansi.StringWidth(strings.Join(tabs, " ─ ")) > w-6 {
		return "─"
	}
	return " ─ "
}

// tabsTitle renders tab names for a box title, the active one highlighted.
func tabsTitle(tabs []string, active int, focused bool, w int) string {
	sep := sBorder.Render(tabSep(tabs, w))
	if focused {
		sep = sBorderOn.Render(tabSep(tabs, w))
	}
	parts := make([]string, len(tabs))
	for i, t := range tabs {
		if i == active {
			parts[i] = sMainTab.Render(t)
		} else {
			parts[i] = sDim.Render(t)
		}
	}
	return strings.Join(parts, sep)
}

// tabAt returns which tab of a main-box title is at column x (relative to
// the box), or -1.
func tabAt(tabs []string, x, boxW int) int {
	pos := 3 // "╭─ "
	for i, t := range tabs {
		w := ansi.StringWidth(t)
		if x >= pos && x < pos+w {
			return i
		}
		pos += w + ansi.StringWidth(tabSep(tabs, boxW))
	}
	return -1
}

// overlayCenter draws box over the middle of the screen lines.
func overlayCenter(screen []string, box string, width int) []string {
	boxLines := strings.Split(box, "\n")
	bw := 0
	for _, l := range boxLines {
		bw = max(bw, ansi.StringWidth(l))
	}
	top := max(0, (len(screen)-len(boxLines))/2)
	left := max(0, (width-bw)/2)
	out := append([]string(nil), screen...)
	for i, bl := range boxLines {
		y := top + i
		if y >= len(out) {
			break
		}
		bg := pad(out[y], width)
		out[y] = ansi.Truncate(ansi.Truncate(bg, left, "")+pad(bl, bw)+ansi.TruncateLeft(bg, left+bw, ""), width, "")
	}
	return out
}

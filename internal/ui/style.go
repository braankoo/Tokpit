package ui

import (
	"fmt"
	"strings"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/braankoo/Tokpit/internal/fit"
)

// ANSI palette indices, so the UI follows the user's terminal theme.
var (
	cAccent = lipgloss.Color("6")
	cGreen  = lipgloss.Color("2")
	cYellow = lipgloss.Color("3")
	cRed    = lipgloss.Color("1")
	cDim    = lipgloss.Color("8")
	cBlue   = lipgloss.Color("4")
)

var (
	sTitle    = lipgloss.NewStyle().Bold(true).Foreground(cAccent)
	sTab      = lipgloss.NewStyle().Padding(0, 1)
	sTabOn    = lipgloss.NewStyle().Padding(0, 1).Bold(true).Reverse(true)
	sHeading  = lipgloss.NewStyle().Bold(true).Foreground(cAccent)
	sDim      = lipgloss.NewStyle().Foreground(cDim)
	sBold     = lipgloss.NewStyle().Bold(true)
	sGood     = lipgloss.NewStyle().Foreground(cGreen)
	sWarn     = lipgloss.NewStyle().Foreground(cYellow)
	sBad      = lipgloss.NewStyle().Foreground(cRed)
	sEarlier  = lipgloss.NewStyle().Foreground(cBlue) // older part of a chat
	sSelected = lipgloss.NewStyle().Bold(true)
	sBox      = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(cAccent).Padding(1, 2)
	sBorder   = lipgloss.NewStyle().Foreground(cDim)
	sBorderOn = lipgloss.NewStyle().Foreground(cAccent)
	sMainTab  = lipgloss.NewStyle().Bold(true).Foreground(cAccent)
)

const (
	kib = 1 << 10
	mib = 1 << 20
	gib = 1 << 30
)

// fmtBytes formats a size in binary units.
func fmtBytes(b uint64) string {
	switch {
	case b >= 100*gib:
		return fmt.Sprintf("%.0f GiB", float64(b)/gib)
	case b >= gib:
		return fmt.Sprintf("%.1f GiB", float64(b)/gib)
	case b >= mib:
		return fmt.Sprintf("%.0f MiB", float64(b)/mib)
	case b >= kib:
		return fmt.Sprintf("%.0f KiB", float64(b)/kib)
	}
	return fmt.Sprintf("%d B", b)
}

// fmtCtx formats a context length: "40k" for multiples of 1024.
// fmtVersion shows a runtime version: "v0.40.16", or a llama.cpp build
// as "b13729" (long form keeps the commit).
func fmtVersion(v string, long bool) string {
	v = strings.TrimPrefix(v, "v")
	if strings.HasPrefix(v, "b") {
		if build, _, ok := strings.Cut(v, "-"); ok && !long {
			return build
		}
		return v
	}
	return "v" + v
}

func fmtCtx(n int) string {
	switch {
	case n <= 0:
		return "–"
	case n%1024 == 0:
		return fmt.Sprintf("%dk", n/1024)
	}
	return fmt.Sprintf("%d", n)
}

// verdictText renders a fit verdict with its mark.
func verdictText(v fit.Verdict) string {
	switch v {
	case fit.Fits:
		return sGood.Render("✔ fits")
	case fit.FitsIfFreed:
		return sWarn.Render("◐ free memory")
	case fit.TooBig:
		return sBad.Render("✘ too big")
	}
	return sDim.Render("? unknown")
}

// fitStyle colours a total by whether it fits now, after freeing, or never.
func fitStyle(total, now, freed uint64) lipgloss.Style {
	switch {
	case total <= now:
		return sGood
	case total <= freed:
		return sWarn
	}
	return sBad
}

// bar draws a horizontal bar of width w with segments of the given fractions.
func bar(w int, parts []float64, styles []lipgloss.Style) string {
	var sb strings.Builder
	used := 0
	for i, p := range parts {
		n := int(p*float64(w) + 0.5)
		if used+n > w {
			n = w - used
		}
		if n <= 0 {
			continue
		}
		sb.WriteString(styles[i].Render(strings.Repeat("█", n)))
		used += n
	}
	if used < w {
		sb.WriteString(sDim.Render(strings.Repeat("░", w-used)))
	}
	return sb.String()
}

// pad right-pads s to width w, measuring visible width.
func pad(s string, w int) string {
	if d := w - lipgloss.Width(s); d > 0 {
		return s + strings.Repeat(" ", d)
	}
	return s
}

// padLeft left-pads s to width w.
func padLeft(s string, w int) string {
	if d := w - lipgloss.Width(s); d > 0 {
		return strings.Repeat(" ", d) + s
	}
	return s
}

// truncate cuts s, which may contain styles, to w cells.
func truncate(s string, w int) string {
	if w <= 0 {
		return ""
	}
	if ansi.StringWidth(s) <= w {
		return s
	}
	return ansi.Truncate(s, w, "…")
}

// fit makes s exactly w cells wide: cut or padded.
func fitWidth(s string, w int) string {
	return pad(truncate(s, w), w)
}

// verdictMark is the one-cell form of a verdict, for narrow lists.
func verdictMark(v fit.Verdict) string {
	switch v {
	case fit.Fits:
		return sGood.Render("✔")
	case fit.FitsIfFreed:
		return sWarn.Render("◐")
	case fit.TooBig:
		return sBad.Render("✘")
	}
	return sDim.Render("?")
}

// fmtSize is a compact size for narrow lists: "4.9G", "258M".
func fmtSize(b uint64) string {
	switch {
	case b >= 100*gib:
		return fmt.Sprintf("%.0fG", float64(b)/gib)
	case b >= gib:
		return fmt.Sprintf("%.1fG", float64(b)/gib)
	}
	return fmt.Sprintf("%.0fM", float64(b)/mib)
}

// firstLine returns the first non-empty line of s.
func firstLine(s string) string {
	for _, l := range strings.Split(s, "\n") {
		if l = strings.TrimSpace(l); l != "" {
			return l
		}
	}
	return ""
}

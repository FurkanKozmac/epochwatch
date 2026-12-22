# vhs demo.tape  ->  docs/demo.gif (needs vhs and `epochwatch` on PATH)
Output docs/demo.gif

Require epochwatch

Set Shell "bash"
Set Width 1400
Set Height 800
Set FontSize 15
Set Padding 16
Set Theme "Catppuccin Mocha"

Env COLORTERM "truecolor"

Hide
Type "clear && epochwatch --demo --speed 200 --demo-start 870"
Enter
Sleep 800ms
Show

# 870 s plus the hidden 800 ms: the first frame shows baseline done, augmented in its 3rd epoch
Sleep 13200ms
# hold the last screen (the demo loops after 6 s)
Sleep 3s

Hide
Ctrl+C

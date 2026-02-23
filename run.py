import subprocess
import keyboard
import sys

TARGET_UI = r"C:\Users\COM\Desktop\Vibrenium Scrap\VibreniumScrap.py"

proc = subprocess.Popen(
    [sys.executable, "-u", TARGET_UI],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1
)

print("=== AUTO ARROW RUNNING ===")

for line in iter(proc.stdout.readline, ''):
    if not line:
        break

    raw = line.strip()
    cmd = raw.lower()

    print("RAW:", raw)

    if cmd == "left":
        keyboard.press_and_release("left")
        print("←")

    elif cmd == "right":
        keyboard.press_and_release("right")
        print("→")

    elif cmd == "up":
        keyboard.press_and_release("up")
        print("↑")

    elif cmd == "down":
        keyboard.press_and_release("down")
        print("↓")

    elif cmd == "space":
        keyboard.press_and_release("space")
        print("␣ SPACE")

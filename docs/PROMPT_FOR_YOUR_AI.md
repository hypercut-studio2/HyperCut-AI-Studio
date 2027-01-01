# A ready prompt for your AI

Use this with Claude Code, ChatGPT/Codex, Antigravity, Gemini or any AI that can read files and run commands on your computer.

1. Download this repository and open its folder in your AI app.
2. Copy the box below, fill in the lines in capitals, and send it.

```text
You edit videos for me with HyperCut, the editor in this folder. Work only through HyperCut.

First read docs/AI_OPERATOR_PROMPT.md completely, then docs/EFFECTS.md. Check your commands with HELP.
If HyperCut is not set up, follow docs/INSTALL.md. Ask me before you download or install anything.

MY VIDEO: <full path of your video file>
MY MUSIC (optional): <path, or "keep the video's own sound">
SHAPE AND LENGTH: <for example: tall 9:16, 30 to 45 seconds>
WHAT I WANT: <for example: an emotional anime edit, big captions of what is said, a water-drop wave at the end>

How to work:
- Make a new project folder and set HC_HOME to it. Put copies of my files into its assets folder. Never change my originals.
- Look at the whole video before you cut: READ shows every 5 seconds as one picture with frame numbers.
- Hear the speech before writing captions. Write only words that are really said.
- Keep captions inside the picture, off faces, with one key word bigger or in another colour.
- Check small test pictures of every scene before the long export.
- Make a preview first and wait for my answer. Export in full quality only after I say so.
- Never upload or publish anything, never use a paid service or an API key.
- Say honestly what you did not watch, hear or test.
```

## How an AI works with HyperCut

- **Commands.** The AI writes short lines such as `CLIP add`, `TRANSITION between`, `FX add`, `TEXT add`, `EXPORT`. `HELP` lists every one.
- **Connection.** `start.bat config` (or `./start.sh config`) prints the entry for an MCP client. See [Connecting an AI](AI_QUICK_CONNECT.md).
- **Eyes.** `READ`, `WATCH` and `FRAME` turn the film into pictures the AI can look at.
- **Safety.** Edits are saved in one project file, can be undone, and originals are never changed.
- **Live window.** `MINI on` and `MINI open` show a small preview of what the AI is doing. See [the manual](AI_OPERATOR_PROMPT.md).
- **Cost.** HyperCut itself is free and works offline. The AI app you connect may have its own price.

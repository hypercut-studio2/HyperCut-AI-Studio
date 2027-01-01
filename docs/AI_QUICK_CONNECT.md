# HyperCut AI Studio • quick connect

## First two minutes on Windows

1. Extract the entire ZIP to a writable directory. In the extracted HyperCut-AI-Studio folder run **.\start.bat**. Keep this console open and visit http://127.0.0.1:8765 in Edge or Chrome. The packaged runtime is under runtime/. No pip install is required for that Windows x64 build.
2. Press **Try a moving title** on an empty project. Import files with **Import**, then use the plus beside a file to place it. Open the panel **Commands**, enter INSPECT timeline and click **Run**. A successful response includes status ok and the sequence duration. Drag the playhead to see any frame, or press **Play**. Finished exports are listed in the panel **Project**. See [STUDIO.md](STUDIO.md).
3. Paste AI_OPERATOR_PROMPT.md into your editor agent's instructions or attach it as a reference. For chat-only apps on desktop or mobile, copy the timeline JSON to the model, share only approved review clips, and paste its DSL into the console. This works without a direct connector. A prompt alone grants no access.

## If another service uses port 8765

From PowerShell set `$env:HC_PORT='8875'` before running the launcher. Use the address printed at startup. The MCP server has its own port, set with HC_MCP_PORT. To keep an existing 0.1 project, close the old server and copy its whole studio directory to the new installation. Keep a backup before editing. Use a fresh destination for tests and avoid opening a 0.3 project in an older build. Opening a 0.2 project in 0.3 upgrades it on the first edit and keeps a recovery copy under backups/.

## Phone on a trusted private Wi-Fi network

Restart the server with **.\start.bat mobile** (Unix **sh start.sh mobile**). The console prints a random token and candidate phone URLs. Open the URL containing the computer's Wi-Fi IPv4 address on your selected port (default 8765) and enter the token. If necessary allow the app on the private network only. Keep the PC awake. On Android 10 or later you can also install the included development-signed HyperCut-Android.apk and enter the same private HTTP address or a trusted HTTPS origin. It uses the host timeline in a WebView, with Android file selection and download handling. Rendering and inference stay on the PC. Use the browser on iOS. HTTP on a LAN is unencrypted. For sensitive material use a private HTTPS reverse proxy with authentication. Service workers and home-screen install features depend on browser and secure context. Never forward the raw ports to the internet.

## Direct local MCP

Run **.\runtime\HyperCut.exe config** in the extracted folder. In a source checkout use **.\.venv\Scripts\python launcher.py config** or **.venv/bin/python launcher.py config** after installation. This prints the correct absolute executable and arguments as JSON. Merge its hypercut entry into existing mcpServers without replacing other tools. The entry includes HC_HOME, so the client opens the same workspace from any directory. See also [mcp-config.json](../examples/mcp-config.json). Restart the MCP client and ask it to use execute with the single string INSPECT timeline. Expect a structured project. Permit only operations appropriate for the active job.

- **Claude Desktop** with local server configuration enabled. Open Settings → Developer → Edit Config. Merge the generated JSON into claude_desktop_config.json and fully restart. For **Claude Mobile**, use the phone console above. Local stdio is confined to the host. Cloud-based [remote connectors](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp) require reachable infrastructure, supported authentication and an eligible account.
- **Gemini CLI**. Merge the same generated JSON into ~/.gemini/settings.json and restart. Use /mcp to inspect tools. See [Gemini CLI MCP](https://geminicli.com/docs/tools/mcp-server/). The consumer Gemini app can use the console workflow. A Gemini API integration can map its functions to the OpenAPI methods below.
- **ChatGPT**. Use the console on any platform. For local Codex clients with MCP support, use the generated executable and args as command and args under [mcp_servers.hypercut] in ~/.codex/config.toml. Windows paths in TOML should use single quotes. For ChatGPT workspaces with custom remote integrations, an administrator must provide a reachable HTTPS MCP gateway with appropriate client authentication and origin handling, then register its URL. This archive has no hosted gateway or OAuth issuer. [OpenAI's Actions guidance](https://developers.openai.com/api/docs/actions/introduction) treats GPT Actions as legacy. Where still enabled, use a private authenticated HTTPS deployment, add its servers URL to interfaces/openapi.json, import the schema and configure bearer auth. Localhost is not reachable from a cloud connector.
- **Other agents** can use stdio via the generated config, or start **.\runtime\HyperCut.exe mcp streamable-http** for http://127.0.0.1:8766/mcp. For legacy SSE run **.\runtime\HyperCut.exe mcp sse** for http://127.0.0.1:8766/sse instead. Only one HTTP transport per port. Set HC_MCP_PORT to run another. Source equivalent is python launcher.py mcp followed by the transport. MCP HTTP binds loopback and has no token layer. Do not expose it. Keep the API server running on 8765 to resolve media URLs.

## Several apps at one film

Link each app as above, with the same workspace. Then tell each one which seat it has, for example: *Join the HyperCut team as Shots with the name Claude. Use only the tools of HyperCut. Work until team.wait has nothing new for you, then tell me what is open.* The others are Titles, Sound, Effects, Precision and Check. Several sessions of one app work as well, and so does one session that holds several seats and passes `by` with every edit.

The page shows a cursor with a name for each. You can pause and stop every one, and take back the work of one alone. No key is stored in HyperCut. Each app uses the account that you have for it, so seven of them use about seven times as much. Nobody has to fill all seats: the helpers of HyperCut can take the rest. See [TEAM.md](TEAM.md).

The automated tests connect four separate MCP clients, each with a server of its own, to one film. Real AI apps in several seats at once have not been tried.

## MCP tools and their equivalents

| Task | MCP tool | DSL through `execute`, REST, WebSocket, CLI or SDK |
|---|---|---|
| Discover | project.capabilities | `HELP` |
| Read state | timeline.inspect | `INSPECT timeline --compact` |
| Edit, batch, validate | execute (dry_run to validate) | any commands |
| Snapshot, restore | execute | `SNAPSHOT x`, `RESTORE x` |
| Compare versions | project.diff | `INSPECT diff x` |
| Gaps, overlaps, conflicts | timeline.find_issues | `INSPECT gaps` and others |
| Media | asset.list | `IMPORT`, `PROXY`, `RELINK` |
| See a film before and after an edit | film.read | `READ raw 0 5`, `READ timeline 0 5 AFTER raw 0 5`, `READ raw FRAME 135`, `READ done`. See [READ.md](READ.md) |
| Two versions of the strongest moment, and the person's choice | execute, render.export | `AB make`, `AB choose B sound=A`, `AB rest`. See [PREVIEW.md](PREVIEW.md) |
| A small film with sound before the full export | execute, render.export | `PREVIEW film`, `PREVIEW good`. See [PREVIEW.md](PREVIEW.md) |
| See a whole film or a reference at once | film.read with whole or beside | `WATCH raw`, `WATCH mine.mp4 VS other.mp4`. See [WATCH.md](WATCH.md) |
| See pictures | inspect.frame, inspect.contact_sheet | `FRAME`, `SHEET` |
| See motion | inspect.video_clip | `PREVIEW` |
| Shape and measure motion | execute | `KEYFRAME insert`, `replace`, `smooth`, `INSPECT curve` |
| Understand footage | inspect.segment, inspect.measure | `INSPECT segment raw 2 6`, `INSPECT motion` and others. See [PERCEPTION.md](PERCEPTION.md) |
| Put cuts, titles and effects exactly on the beat | inspect.detail to look, then execute | `INSPECT detail 3 4.5`, `SYNC show`, `SYNC fix`, `CLIP nudge`. See [PRECISION.md](PRECISION.md) |
| Measure | inspect.events, inspect.search, inspect.safe_zones, inspect.perceive_video | `INSPECT events` and others |
| Plan, build, review, correct | project.plan | `PLAN draft`, `build`, `review`, `fix`. See [DIRECTOR.md](DIRECTOR.md) |
| Work in a team | team.join, team.post, team.wait | `TEAM join`, `say`, `at`, `claim`, `show`. See [TEAM.md](TEAM.md) |
| A first version by the built-in helpers | execute | `TEAM start "30 seconds, calm"` |
| Remember decisions | project.memory | `MEMORY show`, `approve`, `reject` |
| Compare two versions | inspect.measure | `INSPECT differences rough now` |
| Check | inspect.quality | `QUALITY` |
| Find a shot by description | inspect.find | `FIND "WORDS"` |
| Choose a font | inspect.fonts | `FONTS "bold condensed"` |
| Rain, glitch, film looks and other effects | inspect.effects to see them, then execute | `FX list GROUP --sheet`, `FX add`. See [EFFECTS.md](EFFECTS.md) |
| Running back and forward, cut-outs, even colours, formulas | execute | `TIME add`, `POPOUT`, `COLOR auto`, `FORMULA add` |
| Titles, name bars, price cards | execute | `TEMPLATE list`, `TEMPLATE add`, `BRAND set`. See [TEMPLATES.md](TEMPLATES.md) |
| Meet a brief | project.check | `BRIEF set`, `CHECK`, `CHECK fix`. See [BRIEF.md](BRIEF.md) |
| Edit by speech, captions | execute | `TRANSCRIPT`, `CAPTIONS auto CLIP` |
| Reorder, close gaps, transitions between shots | execute | `CLIP move ... INSERT all`, `CLIP trim ... RIPPLE all`, `TRANSITION between` |
| What was changed, saved versions, loudness per track | inspect.measure or execute | `INSPECT history`, `INSPECT versions`, `INSPECT loudness` |
| Recover exports | render.status | `JOB list`, `JOB retry` |
| Deliver | render.export, render.status (stop=true ends it), render.verify | `EXPORT`, `VERIFY`. See [VERIFY.md](VERIFY.md) |

Clients written for 0.2 keep working. `execute`, `inspect.perceive_video` and `inspect.video_clip` keep their names and arguments.

## REST, WebSocket and local CLI

PowerShell from the ZIP directory

```powershell
.\runtime\HyperCut.exe cli "INSPECT timeline"
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/exec -ContentType application/json -Body '{"script":"INSPECT timeline"}'
```

Use /docs for interactive OpenAPI, /openapi.json for generated schema, POST /upload multipart field file, GET /library, POST /exec, GET /inspect/perceive_video?asset=timeline and POST /inspect/video_clip?start=0&end=1&fps=24&resolution=640x360. Upload before IMPORT. GET /out/{name} supports byte ranges. Send the same JSON batches to ws://127.0.0.1:8765/ws for one reply per request. When HC_TOKEN is set send Authorization Bearer with that secret or use the PWA session cookie. Use the separate source CLI python hypercut.py -f examples/opening.hcs for files. Set HC_HOME to an absolute directory in every process to share another project. The CLI also accepts --home, --dry-run, --expect-revision and --compact.

New in 0.3: GET /capabilities?topic=SET, GET /status for cheap change detection, POST /jobs with {"command":"EXPORT final.mp4"}, GET /jobs/{id} and DELETE /jobs/{id}. POST /exec also accepts dry_run, expect_revision and request_id. For Python programs use the [SDK](SDK.md).

These connections do not include model accounts or subscriptions. The two-minute path assumes extracted files and local client access. New environments, dependency downloads, cloud gateway setup and permissions can take longer.

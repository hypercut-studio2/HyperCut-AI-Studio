"""Machine-readable command language. One source for discovery, checks and hints."""

import difflib

VERSION = "0.9.0"
PROTOCOL = 3
SCHEMA = 3  # project.hcut database version


def _p(
    kind, desc, default=None, lo=None, hi=None, unit=None, hard=None, group="", **extra
):
    d = dict(type=kind, description=desc, group=group)
    if default is not None:
        d["default"] = default
    if lo is not None or hi is not None:
        d["recommended_range"] = [lo, hi]
    if hard:
        d["limits"] = list(hard)
    if unit:
        d["unit"] = unit
    return {**d, **extra}


def _group(name, **rows):
    return {k: {**v, "group": name} for k, v in rows.items()}


CANVAS = "canvas fraction"
PROPERTIES = {
    **_group(
        "transform",
        x=_p(
            "number",
            "Horizontal position of the anchor",
            0.5,
            -1,
            2,
            CANVAS,
            (-100, 100),
        ),
        y=_p(
            "number", "Vertical position, 0 is the top", 0.5, -1, 2, CANVAS, (-100, 100)
        ),
        ax=_p("number", "Horizontal anchor inside the layer", 0.5, 0, 1, CANVAS),
        ay=_p("number", "Vertical anchor inside the layer", 0.5, 0, 1, CANVAS),
        scale=_p("number", "Uniform scale", 1, 0, 10, "ratio", (-100, 100)),
        sx=_p("number", "Extra horizontal scale", 1, -10, 10, "ratio", (-100, 100)),
        sy=_p("number", "Extra vertical scale", 1, -10, 10, "ratio", (-100, 100)),
        rotation=_p("number", "Counterclockwise rotation", 0, None, None, "degrees"),
        opacity=_p("number", "Layer opacity", 1, 0, 1, "ratio"),
        tiltx=_p("number", "Perspective tilt around X", 0, -80, 80, "degrees"),
        tilty=_p("number", "Perspective tilt around Y", 0, -80, 80, "degrees"),
        fliph=_p("switch", "Mirror horizontally", False),
        flipv=_p("switch", "Mirror vertically", False),
        cover=_p("switch", "Fill the canvas instead of fitting inside it", False),
        crop=_p(
            "vector4",
            "Source bounds left,top,right,bottom",
            None,
            0,
            1,
            "source fraction",
        ),
        blend=_p("choice", "Blend mode", "normal"),
    ),
    **_group(
        "matte",
        mask=_p("choice", "Primary mask shape"),
        mx=_p("number", "Mask centre X", 0.5, 0, 1, CANVAS),
        my=_p("number", "Mask centre Y", 0.5, 0, 1, CANVAS),
        mw=_p("number", "Mask half width", None, 0, 1, CANVAS),
        mh=_p("number", "Mask half height", None, 0, 1, CANVAS),
        radius=_p(
            "number",
            "Circle radius of the short edge, or text box corner pixels",
            0.35,
            0,
            None,
        ),
        angle=_p("number", "Mask rotation", 0, None, None, "degrees"),
        expand=_p(
            "number", "Grow or shrink the mask", 0, -200, 200, "pixels", (-1000, 1000)
        ),
        feather=_p("number", "Mask softness", 0, 0, 200, "pixels", (0, 1000)),
        points=_p("json", "Polygon or cubic path vertices"),
        progress=_p("number", "Filled part of a progress shape", 1, 0, 1, "ratio"),
        invert=_p("switch", "Invert the mask", False),
        chroma=_p("color", "Key colour to remove"),
        similarity=_p("number", "Key tolerance", 0.24, 0, 1.7),
        smooth=_p("number", "Key edge softness", 0.15, 0, 1),
        spill=_p("number", "Key colour spill removal", 0, 0, 1),
        cutout=_p(
            "switch", "Local neural foreground cutout", False, requires="u2netp.onnx"
        ),
    ),
    **_group(
        "type",
        text=_p("string", "Displayed copy"),
        font=_p("string", "Font name such as Oswald Bold, or a file in fonts/. See FONTS"),
        fallback=_p("string", "Comma-separated fallback font files"),
        size=_p("number", "Font size", 54, 8, 400, "pixels", (0.5, 4096)),
        tracking=_p("number", "Extra letter spacing", 0, -20, 100, "pixels"),
        spacing=_p("number", "Extra word spacing", 0, -20, 200, "pixels"),
        leading=_p("number", "Line height", 1.22, 0.8, 3, "multiple", (0.01, 20)),
        wrap=_p(
            "number",
            "Maximum line width. Default is 94% of the canvas",
            None,
            20,
            None,
            "pixels",
        ),
        align=_p(
            "choice",
            "Line alignment inside the block",
            "center",
            choices=["left", "center", "right"],
        ),
        origin=_p(
            "choice",
            "Which block edge sits on POS x. Use left for a fixed left margin",
            "center",
            choices=["left", "center", "right"],
        ),
        axes=_p("json", 'Variable font axes such as {"wght":720}'),
        arc=_p("number", "Vertical bend", 0, -200, 200, "pixels"),
        path=_p("json", "Cubic baseline in canvas fractions"),
        underline=_p("switch", "Underline", False),
        strike=_p("switch", "Strike through", False),
        color=_p("color", "Fill colour", "#ffffff"),
        gradient=_p("color", "Second fill colour"),
        radial=_p("switch", "Radial instead of vertical gradient", False),
        texture=_p("string", "Image in assets/ used as fill"),
        box=_p("color", "Rounded background box"),
        padding=_p("number", "Box padding", 10, 0, 200, "pixels", (0, 2000)),
        stroke=_p("string", "One outline: STROKE #000000 4"),
        strokes=_p("json", 'Outlines [["#color",pixels],...] widest first'),
        shadow=_p("string", "x,y,blur,#color"),
        glowtext=_p("color", "Outer glow colour"),
        inner=_p("color", "Inner glow colour"),
        depth=_p("number", "Extrusion", 0, 0, 128, "pixels"),
        highlight=_p("color", "Colour of the active word"),
        word_highlight=_p("color", "Alias of highlight"),
        words=_p("json", "Local word intervals [[start,end],...] in seconds"),
        spans=_p(
            "json", 'Coloured ranges [{"from":0,"to":5,"color":"#ff0000"}] by character'
        ),
        style=_p(
            "choice",
            "Kinetic treatment",
            choices="wave typewriter slide kinetic bounce pop glitch spin3d fade rise elastic".split(),
        ),
        unit=_p("choice", "What STAGGER counts", choices=["char", "word", "line"]),
        stagger=_p("number", "Delay between units", 0.045, 0, 1, "seconds", (0, 60)),
        cycle=_p("number", "Repeat entrances. 0 plays once", 0, 0, 60, "seconds"),
        cps=_p("number", "Typewriter speed", 16, 1, 100, "characters/second"),
    ),
    **_group(
        "color",
        exposure=_p("number", "Exposure", 0, -4, 4, "stops", (-20, 20)),
        contrast=_p("number", "Contrast", 0, -100, 100, "points"),
        brightness=_p("number", "Brightness", 0, -100, 100, "points"),
        temperature=_p(
            "number", "Warm positive, cool negative", 0, -100, 100, "points"
        ),
        tint=_p("number", "Magenta positive, green negative", 0, -100, 100, "points"),
        highlights=_p("number", "Bright tones", 0, -100, 100, "points"),
        shadows=_p("number", 'Dark tones. On text also a list ["x,y,blur,#color",...] of soft copies behind the letters, for neon glow', 0, -100, 100, "points"),
        whites=_p("number", "Brightest tones", 0, -100, 100, "points"),
        blacks=_p("number", "Darkest tones", 0, -100, 100, "points"),
        saturation=_p("number", "Saturation", 0, -100, 100, "points"),
        vibrance=_p("number", "Saturation of muted colours", 0, -100, 100, "points"),
        fade=_p("number", "Lifted, faded look", 0, 0, 100, "points"),
        lut=_p("string", "Cube file in luts/"),
        intensity=_p("number", "LUT mix", 1, 0, 1, "ratio"),
        curves=_p("json", 'Tone curves {"rgb":[[0,0],[1,1]]}. Keys rgb r g b luma'),
        wheels=_p("json", "[lift,gamma,gain] RGB triples"),
    ),
    **_group(
        "effect",
        lens=_p("number", "Disk aperture blur radius", 0, 0, 60, "pixels", (0, 120)),
        blur=_p("number", "Gaussian blur", 0, 0, 120, "pixels", (0, 1000)),
        glow=_p("number", "Bright-area bloom radius", 0, 0, 120, "pixels", (0, 1000)),
        motion=_p("number", "Horizontal streak length", 0, 0, 200, "pixels", (0, 4096)),
        radial_blur=_p("number", "See EFFECT id radial amount", 0, 0, 100),
        aberration=_p(
            "number", "Red and blue displacement", 0, 0, 40, "pixels", (-4096, 4096)
        ),
        vhs=_p("number", "Tape instability", 0, 0, 40, "pixels"),
        shake=_p("number", "Camera shake. Edges extend", 0, 0, 80, "pixels"),
        flash=_p("number", "Repeating flash gain. Check photosensitivity", 0, 0, 1),
        vignette=_p("number", "Corner darkening", 0, 0, 2),
        pixelate=_p("number", "Mosaic block", 0, 0, 200, "pixels"),
        halftone=_p("number", "Dot period", 0, 0, 100, "pixels"),
        halation=_p(
            "number", "Red highlight bleed radius", 0, 0, 80, "pixels", (0, 1000)
        ),
        edges=_p("number", "Edge gain", 0, 0, 5),
        grid=_p(
            "number", "Repeat the picture N times per axis", 0, 0, 12, "tiles", (0, 64)
        ),
        grain=_p("number", "Film grain deviation", 0, 0, 0.2),
        sharpen=_p("number", "Fine sharpening gain", 0, 0, 3),
        clarity=_p("number", "Local contrast gain", 0, 0, 3),
    ),
    **_group(
        "audio",
        volume=_p("number", "Linear gain", 1, 0, 4, "ratio", (0, 100)),
        pan=_p("number", "Left -1, right 1", 0, -1, 1, "ratio", (-1, 1)),
        fadein=_p("time", "Fade from silence", 0),
        fadeout=_p("time", "Fade to silence", 0),
        mute=_p("switch", "Silence the clip", False),
        preserve=_p("switch", "Keep pitch when retimed", False),
    ),
    **_group(
        "time",
        flow=_p("switch", "Optical-flow frame interpolation", False),
        rife=_p("string", "RIFE model file or off", requires="rife49.onnx"),
        time=_p(
            "number", "Keyframe only: normalized source progress", None, 0, 1, "ratio"
        ),
    ),
    **_group(
        "shortcut",
        pos=_p("vector2", "Sets x,y"),
        center=_p("vector2", "Sets mask centre mx,my"),
        anim_in=_p("choice", "0.35 s entrance"),
        anim_out=_p("choice", "0.35 s exit"),
    ),
}
PROPERTIES.pop("radial_blur")

T = "Time: 2, 2.5s, 150ms, f:42, HH:MM:SS:FF, beat:1"


def _c(name, syntax, summary, example, mutates=True, since="0.1", notes=None):
    d = dict(
        command=name,
        syntax=syntax,
        summary=summary,
        example=example,
        mutates=mutates,
        since=since,
    )
    return {**d, "notes": notes} if notes else d


COMMANDS = [
    _c(
        "PROJECT new",
        "PROJECT new NAME WIDTHxHEIGHT RATEfps",
        "Reset the sequence. UNDO restores it",
        'PROJECT new "Promo" 1920x1080 30fps',
    ),
    _c(
        "PROJECT resize",
        "PROJECT resize WIDTHxHEIGHT",
        "Change canvas size",
        "PROJECT resize 1080x1920",
    ),
    _c(
        "PROJECT rate",
        "PROJECT rate Nfps",
        "Change the pictures per second of a project that exists. All times stay",
        "PROJECT rate 60fps",
        since="0.7",
        notes="A cut is at best half a picture away from the beat: 17 ms at 30 pictures a second, 8 ms at 60, 5 ms at 100",
    ),
    _c(
        "PROJECT background",
        "PROJECT background COLOR | gradient A B | image ASSET | blur R",
        "Set the backdrop",
        "PROJECT background gradient #030512 #253a70",
    ),
    _c(
        "PROJECT shutter",
        "PROJECT shutter DEGREES SAMPLES",
        "Temporal supersampling motion blur",
        "PROJECT shutter 180 4",
    ),
    _c(
        "PROJECT gpu",
        "PROJECT gpu on|off",
        "OpenCL normal compositing",
        "PROJECT gpu off",
        since="0.2",
    ),
    _c(
        "IMPORT",
        "IMPORT FILE AS ID",
        "Register a file from assets/",
        'IMPORT "take.mp4" AS raw',
    ),
    _c(
        "RELINK",
        "RELINK ASSET FILE",
        "Point an asset at another file. Length and streams are checked",
        "RELINK raw take2.mp4",
        since="0.3",
    ),
    _c("PROXY", "PROXY ASSET", "Create a 640-wide review copy", "PROXY raw"),
    _c(
        "BEATS", "BEATS ASSET", "Detect onsets and store them for beat:N", "BEATS music"
    ),
    _c(
        "PROJECT rename",
        "PROJECT rename NAME",
        "Give the project another name",
        'PROJECT rename "Sunday walk"',
        since="0.5",
    ),
    _c("MARKER", "MARKER NAME AT T | drop NAME", "Set or remove a marker", "MARKER hook AT f:6"),
    _c(
        "TRACK",
        "TRACK add TYPE ID | lock|mute|hide|solo ID on|off | volume ID 0..10 | pan ID -1..1 | raise ID | drop ID",
        "Manage tracks. Later tracks paint above",
        "TRACK add overlay V2",
        notes="volume and pan act on everything on the track, after the clips. solo silences the "
        "other tracks, also in exports. drop needs an empty track",
    ),
    _c(
        "CLIP add",
        "CLIP add ASSET ON TRACK AT T [IN T OUT T] [DUR T] AS ID [INSERT on|all] [PROPERTY VALUE...]",
        "Place footage or sound",
        "CLIP add raw ON V1 AT 0 IN 1s OUT 3s AS shot",
        notes="INSERT puts it at the cut nearest to AT and moves what follows. all also moves "
        "titles, sounds and markers that belong to the moved shots",
    ),
    _c(
        "CLIP edit",
        "CLIP split ID AT T AS NEW | trim ID START END [RIPPLE on|all] | slip ID DELTA | slide ID LEFT RIGHT DELTA | roll LEFT RIGHT AT T | move ID AT T [ON TRACK] [SNAP T | INSERT on|all]",
        "Timeline edits",
        "CLIP split shot AT 2s AS shot_b",
        notes="trim RIPPLE keeps the beginning where it was and closes the gap. move INSERT "
        "reorders shots without leaving a hole. all also moves what lies over the moved shots",
    ),
    _c(
        "CLIP remove",
        "CLIP lift|delete ID | ripple ID [all]",
        "Remove a clip. ripple closes the gap",
        "CLIP ripple shot",
        notes="ripple ID all also moves titles, sounds and markers that belong to later shots. "
        "The warning left_behind names clips whose footage is gone",
    ),
    _c(
        "CLIP copy",
        "CLIP duplicate|loop|boomerang|extract ID AS NEW [AT T] [ON TRACK] [INSERT on|all]",
        "Copy a clip or extract its sound",
        "CLIP extract shot AS voice",
    ),
    _c(
        "CLIP nudge",
        "CLIP nudge ID start|end|both|content BY T",
        "Move an edge, a clip or what it shows by a tiny step, such as 10ms or 1f",
        "CLIP nudge shot2 start BY -10ms",
        since="0.7",
        notes="The neighbour on the same row goes along with start and end, so no hole appears. Sound is exact to the "
        "sample. A picture changes with a frame, and the warning between_frames says when that is",
    ),
    _c(
        "SYNC beats",
        "SYNC beats [CLIP]",
        "Find the exact beat of the music and store it",
        "SYNC beats music",
        since="0.7",
        notes="The tempo is measured over the whole piece, so it does not drift away. The beat follows the music when it is "
        "moved. exact_ms says how far it may be wrong. BEATS ASSET stores every onset instead, in seconds of the file",
    ),
    _c(
        "SYNC show",
        "SYNC show [CLIP...|T T] [TO beat|half|bar|hit] [FROM CLIP]",
        "How far every cut, title and effect is from the beat, in milliseconds. Minus is too early",
        "SYNC show",
        False,
        since="0.7",
        notes="Measured from the beat to the first new picture. frame_ms is the length of a picture and best_possible_ms half "
        "of it. TO hit takes single strong hits, for music without an even beat",
    ),
    _c(
        "SYNC fix",
        "SYNC fix [CLIP...|T T] [WITHIN T] [TO beat|half|bar|hit] [FROM CLIP]",
        "Put cuts, titles and effects on the frame closest to the beat",
        "SYNC fix WITHIN 100ms",
        since="0.7",
        notes="Neighbours give and take, so nothing else moves. New pictures at an edge are looked at first, so that none "
        "of another shot appears. stay lists what was left alone, with the reason. Without WITHIN nothing moves by more than 120 ms",
    ),
    _c(
        "TIME add",
        "TIME add CLIP NAME [AT T] [FOR T] [BACK N] [TIMES N] [AMOUNT 0..1] [RATE N] [BPM N BEAT T | HITS T,T,...]",
        "A ready-made play with time, such as rewind",
        "TIME add shot2 rewind AT 1.2 FOR 0.8",
        since="0.7",
        notes="Works on footage, nested clips, titles and drawn scenes. The clip keeps its length and its place. AT is counted from "
        "the visible beginning of the clip. BACK is how far rewind runs back, against FOR. velocity uses the beat of the film after "
        "SYNC beats. KEYFRAME on time replaces all plays",
    ),
    _c(
        "TIME off",
        "TIME off CLIP [NAME]",
        "Take plays with time off",
        "TIME off shot2",
        since="0.7",
    ),
    _c(
        "TIME list",
        "TIME list",
        "All plays with time, their settings and a drawing of their curve",
        "TIME list",
        False,
        since="0.7",
    ),
    _c(
        "CLIP other",
        "CLIP attributes ID TO ID | replace ID WITH ASSET | link ID ID | unlink ID | reverse ID | freeze ID AT T",
        "Other clip operations",
        "CLIP reverse shot",
    ),
    _c(
        "TEXT add",
        'TEXT add "COPY" ON TRACK AT T DUR T AS ID [PROPERTY VALUE...]',
        "Add type",
        'TEXT add "Hello" ON T1 AT 0 DUR 2s AS title SIZE 80',
    ),
    _c(
        "SHAPE add",
        "SHAPE add SHAPE ON TRACK AT T DUR T AS ID [PROPERTY VALUE...]",
        "Add a vector shape",
        "SHAPE add circle ON V1 AT 0 DUR 2s AS dot COLOR #ff8800",
    ),
    _c(
        "ADJUST add",
        "ADJUST add ON TRACK AT T DUR T AS ID [PROPERTY VALUE...] | all PROPERTY VALUE...",
        "Grade everything below",
        "ADJUST add ON V2 AT 0 DUR 2s AS look CONTRAST 10",
        notes="ADJUST all CONTRAST 10 changes the whole film and follows its length",
    ),
    _c(
        "SET",
        "SET ID PROPERTY VALUE [PROPERTY VALUE...]",
        "Change properties. See properties",
        "SET title OPACITY 80%",
    ),
    _c(
        "KEYFRAME set",
        "KEYFRAME set ID.PROPERTY AT T VALUE V -> AT T VALUE V EASE CURVE",
        "Animate a numeric property",
        "KEYFRAME set title.scale AT 0 VALUE 1 -> AT 1s VALUE 1.2 EASE ease-out",
        notes="Times are relative to the visible clip start",
    ),
    _c(
        "KEYFRAME clear",
        "KEYFRAME clear ID.PROPERTY",
        "Remove animation from a property",
        "KEYFRAME clear title.scale",
        since="0.3",
    ),
    _c(
        "KEYFRAME replace",
        "KEYFRAME replace ID.PROPERTY AT T VALUE V [EASE CURVE] -> AT T VALUE V [EASE CURVE]",
        "Set the whole curve. Keys that are not listed are dropped",
        "KEYFRAME replace title.scale AT 0 VALUE 1 -> AT 1s VALUE 1.2 EASE snappy",
        since="0.4",
    ),
    _c(
        "KEYFRAME insert",
        "KEYFRAME insert ID.PROPERTY AT T",
        "Add a key on the curve without changing its shape",
        "KEYFRAME insert title.scale AT 0.5",
        since="0.4",
    ),
    _c(
        "KEYFRAME remove",
        "KEYFRAME remove ID.PROPERTY AT T",
        "Delete one key",
        "KEYFRAME remove title.scale AT 0.5",
        since="0.4",
    ),
    _c(
        "KEYFRAME smooth",
        "KEYFRAME smooth ID.PROPERTY [rest|open]",
        "Remove speed jumps between keys. rest starts and ends still",
        "KEYFRAME smooth title.scale",
        since="0.4",
    ),
    _c(
        "TRANSITION",
        "TRANSITION ID in|out NAME T [EASE] | ID in|out off | between LEFT RIGHT NAME T [EASE] | between LEFT RIGHT off | list [ID] [--thumbs]",
        "How a clip begins and ends, and how one shot changes into the next",
        "TRANSITION title in fade 400ms",
        notes="between overlaps two neighbours with footage that was cut off, half on each side, "
        "and crossfades their sound. black, white, burn and leak need no spare footage. "
        "Transitions and fades sit at the visible ends of a clip, also after a trim",
    ),
    _c(
        "JOIN",
        "JOIN OUTGOING INCOMING KIND AS ID [EASE]",
        "Two-input transition over an existing overlap",
        "JOIN a b dissolve AS mix",
    ),
    _c(
        "COLOR auto",
        "COLOR auto CLIP|all [AMOUNT 0..1]",
        "Correct only what is needed: too dark, flat, tinted or pale",
        "COLOR auto all",
        since="0.7",
        notes="The answer says what was found in each clip and which values were set. A good picture is left alone. "
        "all also brings the shots closer together. The values are ordinary settings such as EXPOSURE, so change them as you like",
    ),
    _c(
        "COLOR match",
        "COLOR match CLIP TO CLIP [AMOUNT 0..1]",
        "Make one shot look like another one",
        "COLOR match shot2 TO shot1",
        since="0.7",
    ),
    _c(
        "COLOR balance",
        "COLOR balance CLIP X,Y [FRAME T]",
        "White balance from a place that is white or grey in reality",
        "COLOR balance shot2 0.62,0.4 FRAME 3.2",
        since="0.8",
        notes="X,Y is a place in the finished picture at T, as FRAME T shows it. Without FRAME it is the first picture of the clip",
    ),
    _c(
        "COLOR off",
        "COLOR off CLIP|all",
        "Take all colour settings off",
        "COLOR off shot2",
        since="0.7",
    ),
    _c(
        "COLOR hsl",
        "COLOR hsl ID CHANNEL C HUE D SAT P LUM P",
        "Secondary colour",
        "COLOR hsl shot CHANNEL orange SAT 20",
    ),
    _c(
        "MASK",
        "MASK add ID SHAPE S ... | stack ID union|subtract|intersect|xor SHAPE S ... | clear ID",
        "Edit mattes",
        "MASK add shot SHAPE circle RADIUS 35%",
    ),
    _c("EFFECT", "EFFECT ID NAME VALUE", "Set one effect", "EFFECT shot blur 8"),
    _c(
        "AUDIO",
        "AUDIO duck ID UNDER ID DB [ATTACK T] [RELEASE T] | duck ID off | dsp ID voice|mono|eq|highpass|lowpass|gate|deess|compress|limit|lufs|denoise|pitch|echo|reverb|vocals|formant VALUE|off | master LUFS N [PEAK DB] | master off",
        "Mixing and processing",
        "AUDIO duck bed UNDER voice -14dB",
        notes="voice is clean, warm, bright or phone. mono is left, right or mix, for a voice in one ear. eq takes Hz,Q,dB, and more bands after "
        "semicolons, in quotes. master brings the whole mix to a loudness and limits its peaks",
    ),
    _c(
        "KEYFRAME audio",
        "KEYFRAME audio ID.PROPERTY FROM SOUNDCLIP [BAND bass|mid|high|all] [LOW V] [HIGH V] [FALL T]",
        "Keys that follow what is heard, for example a logo that grows on every beat",
        "KEYFRAME audio logo.scale FROM music BAND bass LOW 1 HIGH 1.15",
        since="0.5",
    ),
    _c(
        "SPEED",
        "SPEED set ID RATE [PRESERVE on] [FLOW on] [RIPPLE on|all] | curve ID PRESET P HYPERFRAME off|optical_flow|rife",
        "Retiming",
        "SPEED set shot 0.5 PRESERVE on",
    ),
    _c(
        "CROP",
        "CROP ID W:H [X,Y]",
        "Crop to a ratio",
        "CROP shot 9:16 50%,50%",
        since="0.2",
    ),
    _c(
        "REFRAME",
        "REFRAME ID [face|subject|CLASS]",
        "Follow a subject",
        "REFRAME shot face",
    ),
    _c(
        "STABILIZE",
        "STABILIZE CLIP [AMOUNT 0..1] [MODE smooth|still] [CROP 2%..30%] | STABILIZE CLIP off",
        "Take the shaking of the camera out. smooth keeps wanted movements, still holds the picture like a tripod",
        "STABILIZE shot AMOUNT 0.7",
        notes="The answer says how much the picture trembled before and trembles now, and how much was cut off at the edges. CROP is the most "
        "that may be cut off, 12% if not given. The position, size and keyframes of the clip stay free, and cut-outs follow. For a long clip "
        "send the same words as a background job first",
    ),
    _c(
        "ATTACH",
        "ATTACH OVERLAY ASSET X,Y,W,H",
        "Follow a tracked region",
        "ATTACH label raw .4,.4,.2,.2",
    ),
    _c(
        "DESILENCE",
        "DESILENCE ID [PAD]",
        "Cut silence and close gaps",
        "DESILENCE talk 80ms",
    ),
    _c(
        "COMPOUND",
        "COMPOUND ID ON TRACK ID...",
        "Group clips into a nested sequence",
        "COMPOUND scene ON V1 a b",
    ),
    _c(
        "NESTED",
        "NESTED ID COMMAND...",
        "Edit inside a group",
        "NESTED scene SET a OPACITY .5",
        since="0.2",
    ),
    _c(
        "MULTICAM",
        "MULTICAM ID ASSET AT T [SYNC]",
        "Switch angle",
        "MULTICAM shot cam2 AT 3s",
        since="0.2",
    ),
    _c(
        "LOTTIE",
        "LOTTIE add FILE AS ID ON TRACK AT T DUR T",
        "Vector animation",
        "LOTTIE add icon.json AS icon ON T1 AT 0 DUR 2s",
        since="0.2",
    ),
    _c(
        "WAVEFORM",
        "WAVEFORM add ASSET AS ID ON TRACK AT T",
        "Draw audio levels",
        "WAVEFORM add voice AS wave ON T1 AT 0",
        since="0.2",
    ),
    _c(
        "SCENE define",
        "SCENE define NAME 'JSON' | load FILE AS NAME | drop NAME",
        "Store a structured animation. See docs/SCENES.md",
        "SCENE load intro.json AS intro",
        since="0.3",
    ),
    _c(
        "SCENE set",
        "SCENE set NAME PATH JSON | remove NAME PATH",
        "Change, append (PATH ending in +) or remove one value",
        "SCENE set intro layers.hero.x 0.4",
        since="0.3",
    ),
    _c(
        "FX add",
        "FX add CLIP|all NAME [AMOUNT 0..1] [IN CUTOUT | OUT CUTOUT] [SPEED N] [SIZE N] [ANGLE DEG] [COLOR #RRGGBB] [FROM T] [TO T] [HITS beat|half|bar|hit|T,T,...] [BPM N] [BEAT T] [SEED N] [FOLLOW on|off]",
        "Put a ready-made effect on a clip, or on the whole picture with all",
        "FX add all rain AMOUNT 0.7",
        True,
        "0.4",
        notes="AMOUNT is 0.5 unless given. FROM and TO are seconds inside the clip. Effects "
        "stack in order. Adding one again replaces it. FX list names them all. On all, the effect "
        "follows the length of the edit unless FOLLOW is off. HITS is for the group beat, zoom-pulse, disco and strobe. "
        "HITS beat follows the exact beat of the film, also when the clip or the music is moved later. After SYNC beats that is the "
        "usual way. HITS 1.2,2.4 names seconds of the clip. IN eyes, whites, irises, pupils or person keeps any effect inside an exact "
        "cut-out, which is measured when it is not there yet, and OUT person puts it behind the person. AMOUNT, SPEED, SIZE and ANGLE "
        "can change while the effect runs: SPEED 0.5>3 goes from one to the other, SPEED 0:0.5,2:3,4:0 follows seconds and values. "
        "SIZE and ANGLE belong to wavy and to the group inside. The group trail draws earlier pictures as well, and the group subject "
        "finds the subject in every picture of a film, which takes about half a second each",
    ),
    _c(
        "FX remove",
        "FX remove CLIP|all NAME|all",
        "Take one effect or all of them off",
        "FX remove all rain",
        True,
        "0.4",
    ),
    _c(
        "FX list",
        "FX list [look|beat|motion|trail|subject|inside|opening|repair|glitch|light|particles|film] [--thumbs|--sheet] [--at T]",
        "Every ready-made effect, described and shown on your own frame",
        "FX list light",
        True,
        "0.4",
    ),
    _c(
        "POPOUT",
        "POPOUT PHOTO [STYLE sticker|shadow|glow|plain] [BACK blur|dim|grey|keep] [ZOOM 1.12] [COLOR C] [AS NEW]",
        "Let the subject of a photo step out in front of its own background",
        "POPOUT photo1 STYLE sticker",
        since="0.7",
        notes="Makes a second clip above the photo and links both. The warning unclear_subject means that the subject does not stand "
        "out well, so look at it with FRAME. On a cut-out, STROKE and SHADOW draw an edge and a shadow around the subject",
    ),
    _c(
        "CUTOUT find",
        "CUTOUT find CLIP eyes|whites|irises|pupils|person|subject|object X,Y|box X,Y,W,H|circle X,Y[,R] [AT X,Y] [FRAME T] [AS NAME] [QUALITY fast|fine|ultra]",
        "Cut something out finer than a pixel and follow it through the clip",
        "CUTOUT find shot1 whites AS eyes",
        since="0.8",
        notes="Numbers are shares of the width and the height, 0,0 is the upper left. With FRAME T they are a place in the finished picture at "
        "T, just as FRAME T shows it. Without it they are a place in the first picture of the footage itself. whites is the white of the eyes behind the lashes, without the "
        "iris. object finds what lies at a point, circle a ball, wheel or plate. AT chooses one of several people. A person who walks in later is "
        "found as well, and hard cuts are noticed. The result is kept in "
        "mattes/ and used with FX add CLIP NAME IN CUTOUT or OUT CUTOUT, with CUTOUT only and CUTOUT front. It takes about 0.2 to 1 second "
        "for each picture, so for a long clip send the same words as a background job first: the edit then finds everything ready. "
        "fine works at 1920 pixels, ultra at every pixel of the file up to 8K, for strong computers",
    ),
    _c(
        "CUTOUT",
        "CUTOUT only CLIP NAME|off | front CLIP [NAME] [AS NEW] | fix NAME yes|no X,Y[,R] [FRAME T | SECOND S] | set NAME [GROW PX] [SOFT PX] | again NAME [QUALITY Q] | drop NAME",
        "Use and correct exact cut-outs. only takes the background away, front puts the thing in front of the titles",
        "CUTOUT front shot1 person",
        since="0.8",
        notes="only makes everything else see-through, so a clip or a colour on a row below becomes the new background. fix points at a place "
        "that belongs to the thing (yes) or does not (no): in the finished picture at FRAME T, or in the footage at SECOND S as INSPECT cutout shows it. "
        "The correction is carried on in both directions until it is no longer needed, and all other pictures stay as they were. GROW and SOFT move and soften the edge, in pixels of a film "
        "that is 1920 wide. INSPECT cutout NAME shows the edge enlarged",
    ),
    _c(
        "CUTOUT show",
        "CUTOUT show [NAME]",
        "All exact cut-outs, how good they are and who uses them",
        "CUTOUT show",
        False,
        since="0.8",
    ),
    _c(
        "INSPECT cutout",
        "INSPECT cutout NAME [SECOND | FRAME T]",
        "One picture of a cut-out enlarged with its outline, and the mask beside it. area says which part of the footage is shown",
        "INSPECT cutout whites",
        False,
        since="0.8",
    ),
    _c(
        "TEMPLATE list",
        "TEMPLATE list",
        "Designs with named fields, and the brands of this project",
        "TEMPLATE list",
        True,
        "0.4",
    ),
    _c(
        "TEMPLATE add",
        "TEMPLATE add NAME ON TRACK AT T DUR T AS ID [WITH 'JSON'] [BRAND NAME]",
        "Place a filled-in design, laid out for this canvas",
        "TEMPLATE add title ON V1 AT 0 DUR 4s AS open WITH '{\"headline\":\"Hello\"}'",
        True,
        "0.4",
        notes="Words shrink to fit. A design follows later changes of canvas, length and "
        "brand. Built in: lower-third, title, quote, offer, points, end-card",
    ),
    _c(
        "TEMPLATE fill",
        "TEMPLATE fill ID ['JSON'] [BRAND NAME|none]",
        "Change some fields or the brand of a placed design. null restores a default",
        "TEMPLATE fill open '{\"headline\":\"Welcome\"}'",
        True,
        "0.4",
    ),
    _c(
        "TEMPLATE define",
        "TEMPLATE define NAME 'JSON' | load FILE AS NAME | drop NAME",
        "Store your own design with fields. See docs/TEMPLATES.md",
        "TEMPLATE load promo.json AS promo",
        True,
        "0.4",
    ),
    _c(
        "BRAND",
        "BRAND set NAME 'JSON' | drop NAME",
        "Store accent, paper, font, logo and name for templates",
        "BRAND set acme '{\"accent\":\"#ff5a3c\",\"font\":\"Oswald Bold\"}'",
        True,
        "0.4",
    ),
    _c(
        "SCENE add",
        "SCENE add NAME ON TRACK AT T DUR T AS ID [PROPERTY VALUE...]",
        "Place a scene on the timeline",
        "SCENE add intro ON V1 AT 0 DUR 4s AS intro1",
        since="0.3",
    ),
    _c(
        "CHART",
        "CHART add column|bar|line|area|pie|donut|number|progress|race 'DATA'|FILE.csv ON T1 AT T DUR T AS ID [TITLE T] [UNIT U] [COLOR C] [HIGHLIGHT NAME] [BACK C|none] [INK C] [DECIMALS N] [GROW T] [FONT NAME]",
        "A graph that draws itself, with numbers that count up. race lets bars overtake each other over time",
        'CHART add column \'{"Mon":3,"Tue":5,"Wed":8}\' ON T1 AT 0 DUR 4 AS hours TITLE "Hours of practice" UNIT " h" HIGHLIGHT Wed',
        since="0.8",
        notes="DATA is {name: number}, [[name, number], ...] or a CSV file in assets/. race takes {moment: {name: number}}, or a CSV with one column "
        "for each moment. HIGHLIGHT keeps one value in colour and turns the others grey. The graph is a scene, so every layer can be changed with SCENE set",
    ),
    _c(
        "FORMULA",
        'FORMULA add "TEX" ON T1 AT T DUR T AS ID [SIZE N] [COLOR C] [FONT NAME] [WRITE T] [BACK T] [GLOW C] [ALIGN left|center|right] [PROPERTY VALUE...] | set ID ["TEX"] [SIZE ...]',
        "A formula with powers, indices, fractions, roots, sums and integrals. WRITE lets it write itself",
        'FORMULA add "e^{i\\pi} + 1 = 0" ON T1 AT 0 DUR 3 AS euler WRITE 1.2',
        since="0.7",
        notes="The notation is a part of TeX: ^ _ {} \\frac{a}{b} \\sqrt{x} \\int_0^\\infty \\sum_{n=1}^N \\lim_{x \\to 0} \\left( \\right) \\vec{E} \\hat{H} "
        "\\text{words}, Greek letters and the usual signs. WRITE is how long it takes to write itself, BACK how long it takes to vanish the same way at "
        "the end. Inside a scene the same is a layer of the type formula with tex, size, fill, stroke, trim, glow and write",
    ),
    _c(
        "SCENE markers",
        "SCENE markers CLIP [PREFIX P]",
        "Turn scene events into project markers",
        "SCENE markers intro1 PREFIX hit",
        since="0.3",
    ),
    _c(
        "SCENE align",
        "SCENE align NAME [WITHIN T]",
        "Move hits, shakes, bursts and events of a scene to the exact contact",
        "SCENE align duel",
        since="0.5",
    ),
    _c(
        "DUEL",
        "DUEL add SCORE.json ON TRACK AT T DUR T AS ID",
        "Choreographed fight renderer",
        "DUEL add duel.json ON V1 AT 0 DUR 30s AS battle",
        since="0.2",
    ),
    _c(
        "GAUGE",
        "GAUGE add ON TRACK AT T DUR T AS ID",
        "Gauge Blocks lesson renderer",
        "GAUGE add ON V1 AT 0 DUR 20s AS scene1",
        since="0.3",
    ),
    _c(
        "NODE",
        "NODE add KIND ON TRACK AT T DUR T AS ID [PARAMS 'JSON']",
        "Place a registered plugin node",
        "NODE add aurora ON V1 AT 0 DUR 5s AS sky",
        since="0.3",
    ),
    _c(
        "CAPTIONS",
        "CAPTIONS import FILE | auto CLIP [MAX WORDS] ON TRACK PREFIX P [PROPERTY VALUE...] | auto ASSET [MODEL tiny] | style TRACK ... | export FILE",
        "Subtitles",
        "CAPTIONS import talk.srt ON T1 PREFIX sub",
        notes="auto CLIP makes short pieces at the time where they are heard, also after trimming "
        "and moving. auto ASSET uses the times of the file. A name that is both means the clip",
    ),
    _c("SNAPSHOT", "SNAPSHOT NAME | drop NAME", "Save or forget a named version", "SNAPSHOT rough"),
    _c("RESTORE", "RESTORE NAME", "Return to a named version", "RESTORE rough"),
    _c("UNDO", "UNDO [N] | by NAME", "Undo one batch, or the last N. by takes back the work of one editor and keeps what others did. Send alone", "UNDO",
       notes="UNDO by titles removes what the seat Titles made in its last run. Clips that a person changed since stay, and the answer names them"),
    _c("REDO", "REDO [N]", "Redo one batch, or the next N. Send alone", "REDO"),
    _c(
        "INSPECT history",
        "INSPECT history [N]",
        "What UNDO and REDO would do, as commands with their time. The next step comes first",
        "INSPECT history",
        False,
        since="0.5",
    ),
    _c(
        "INSPECT versions",
        "INSPECT versions",
        "Saved versions with time, length and number of clips",
        "INSPECT versions",
        False,
        since="0.5",
    ),
    _c(
        "INSPECT loudness",
        "INSPECT loudness [T T]",
        "LUFS and peak of the finished mix and of every track alone",
        "INSPECT loudness",
        False,
        since="0.5",
    ),
    _c(
        "INSPECT workflow",
        "INSPECT workflow | techniques [NAME]",
        "Read the project workflow or get an editable scene script",
        "INSPECT techniques impact",
        False,
        since="0.9",
    ),
    _c(
        "INSPECT timeline",
        "INSPECT timeline [--compact] [--clips A,B] [--track T] [--kind K] [--range T T] [--limit N] [--offset N]",
        "Read state. Without flags returns the full project",
        "INSPECT timeline --compact --range 0 5s",
        False,
    ),
    _c(
        "INSPECT curve",
        "INSPECT curve ID[.PROPERTY] [--samples N]",
        "Keys, sampled values, peak speed, overshoot and speed jumps",
        "INSPECT curve title.scale",
        False,
        "0.4",
    ),
    _c(
        "INSPECT issues",
        "INSPECT gaps|overlaps|conflicts",
        "Find timeline problems without rendering",
        "INSPECT gaps",
        False,
        "0.3",
    ),
    _c(
        "INSPECT segment",
        "INSPECT segment [ASSET|timeline] T T [--objects] [--transcript]",
        "Everything known about a stretch: shots, movement, subjects, picture, sound",
        "INSPECT segment raw 2 6",
        False,
        "0.5",
        notes="Also as single questions: INSPECT motion, subjects, continuity, composition and "
        "audio_sync, with or without a range. INSPECT frames T T lists every frame of up to 5 s",
    ),
    _c(
        "INSPECT scopes",
        "INSPECT scopes T [CLIP]",
        "Waveform, parade, vectorscope and histogram of one picture",
        "INSPECT scopes 2.5",
        False,
        since="0.8",
        notes="black_point, middle and white_point are brightness in percent. cast says how far grey things lean towards a colour, 0 is neutral. "
        "degrees_from_the_line tells whether skin is too yellow (above 0) or too pink (below 0). sheet is one picture with all scopes",
    ),
    _c(
        "INSPECT detail",
        "INSPECT detail T T [--thumbs]",
        "Up to 5 seconds frame by frame: sound every 10 ms, hits, beats, edits",
        "INSPECT detail 3.2 4.4",
        False,
        since="0.7",
        notes="edges tells how many milliseconds each edit is from the beat. remarks name stray, repeated and black "
        "frames, holes, clicks and edits beside the beat, each with a script that corrects it. "
        "SHEET T T FILE.png --detail draws the same as one picture",
    ),
    _c(
        "INSPECT typography",
        "INSPECT typography [CLIP...]",
        "Font, weight, size, contrast, reading time and collisions of titles",
        "INSPECT typography",
        False,
        "0.5",
    ),
    _c(
        "INSPECT scene",
        "INSPECT scene NAME",
        "Speeds, contacts, sliding feet and joint limits of an animation, with remarks",
        "INSPECT scene duel",
        False,
        "0.5",
    ),
    _c(
        "INSPECT differences",
        "INSPECT differences VERSION [VERSION] [T T]",
        "When and where two versions look or sound different",
        "INSPECT differences rough now",
        False,
        "0.5",
        notes="A version is a snapshot, now, or a file in out/",
    ),
    _c(
        "INSPECT visibility",
        "INSPECT visibility [CLIP...] [T T]",
        "How much of each clip a viewer can really see, and why something is unseen",
        "INSPECT visibility title",
        False,
        "0.5",
        notes="Draws the picture with and without each clip. visible is the share of the clip "
        "itself that reaches the viewer, share is the part of the canvas it changes",
    ),
    _c(
        "INSPECT diff",
        "INSPECT diff SNAPSHOT",
        "Changes since a snapshot",
        "INSPECT diff rough",
        False,
        "0.3",
    ),
    _c(
        "INSPECT video",
        "INSPECT video ASSET|timeline [--transcript] [--objects] [--speakers N]",
        "Measure motion, shots, faces and sound",
        "INSPECT video raw",
        False,
    ),
    _c(
        "INSPECT events",
        "INSPECT events ASSET|timeline",
        "Ranked motion peaks, impacts, silences and camera moves",
        "INSPECT events raw",
        False,
        "0.3",
    ),
    _c(
        "INSPECT search",
        'INSPECT search ASSET|timeline "QUERY" [--limit N]',
        "Search measured content. Says which method answered",
        'INSPECT search raw "fastest camera movement"',
        False,
        "0.3",
    ),
    _c(
        "FIND",
        'FIND "WORDS" [IN ASSET|timeline|all] [--limit N] [--thumbs]',
        "Find moments in footage by describing what is seen, in many languages",
        'FIND "a red car" IN all --limit 3',
        False,
        "0.4",
        notes="Needs the optional SigLIP 2 model. The first question about a file looks "
        "through it. Later ones are quick. match is likely, possible or weak",
    ),
    _c(
        "FONTS",
        'FONTS ["WORDS"] [--text "SAMPLE"] [--limit N] [--thumbs]',
        "Find fonts by look, mood, script or name",
        'FONTS "bold condensed" --limit 5',
        False,
        "0.4",
        notes="FONT accepts the names it returns, with a weight, such as "
        "FONT \"Inter SemiBold Italic\". --text keeps fonts that can draw the sample. "
        "--thumbs adds pictures",
    ),
    _c(
        "INSPECT safezones",
        "INSPECT safezones ASSET|timeline T T",
        "Rank caption positions that avoid faces and busy areas",
        "INSPECT safezones raw 0 3s",
        False,
        "0.3",
    ),
    _c(
        "QUALITY",
        "QUALITY [T T] [--static]",
        "Report technical defects with time ranges",
        "QUALITY",
        False,
        "0.3",
    ),
    _c(
        "QUALITY fix",
        "QUALITY fix",
        "Correct overlapping captions, off-canvas type and clipped gain",
        "QUALITY fix",
        True,
        "0.3",
    ),
    _c(
        "VERIFY",
        "VERIFY FILE [full] | timeline [structural|sampled|full]",
        "A list of checks with PASS, WARNING, FAIL or UNCHECKED, each with its evidence",
        "VERIFY final.mp4",
        False,
        "0.3",
    ),
    _c(
        "SOCIAL",
        "SOCIAL short|reel|tiktok|square|landscape",
        "Resize and check length, loudness and title margins",
        "SOCIAL reel",
        since="0.4",
    ),
    _c(
        "BRIEF",
        "BRIEF set 'JSON' | load FILE | show | clear",
        "Store goals that CHECK can measure",
        """BRIEF set '{"duration": {"max": 15}, "size": "1080x1920", "text": [{"text": "SALE", "to": 3}]}'""",
        since="0.4",
        notes="Goals: duration, size, fps, loudness, cuts, longest_shot, on_beat, "
        "moves_by, longest_silence, quality, verified, safe_area, fill_frame, text, uses, visible, "
        "story, protect, language, palette, max_megabytes. Notes that are not checked: goal, topic, "
        "audience, platform, style, mood. See docs/BRIEF.md",
    ),
    _c(
        "PLAN",
        "PLAN draft | set 'JSON' | load FILE | show | check | build [all] | review [full] | fix | versions | clear",
        "From a brief to a checked edit, step by step",
        "PLAN draft",
        since="0.5",
        notes="draft measures the footage and proposes scenes with reasons. set stores your own or "
        "changed plan. check finds what cannot work. build makes ordinary clips and returns the "
        "commands. review lists what is wrong and in which scene. fix keeps only what measures "
        "better. versions compares snapshots. See docs/DIRECTOR.md",
    ),
    _c(
        "TEAM start",
        'TEAM start ["WISH"] [SEATS shots,titles,sound,effects,precision,check] [FILES A,B]',
        "Seven offline helpers make or improve the film by fixed rules",
        'TEAM start "30 seconds, calm, title \'Our summer\'"',
        since="0.6",
        notes="The answer comes at once, and the work goes on in the background. TEAM show tells how far it is. "
        "Clips that a person made or changed are never moved, cut or removed. The wish may name effects, "
        "such as rewind, glitch or cut out, or say no effects. See docs/TEAM.md",
    ),
    _c(
        "TEAM",
        'TEAM show [N] | files | pause|resume|stop|open [SEAT...] | join SEAT AS NAME | leave SEAT | say SEAT|you "TEXT" [TO SEAT] [AT T] [CLIP ID] | at SEAT [TIME T] [ROW ID] [CLIP ID] [DOING "TEXT"] | claim SEAT ROW|CLIP... [T T] [FOR SECONDS] | release SEAT | hold on|off',
        "Seats, cursors, messages and reservations of the team",
        "TEAM show",
        False,
        since="0.6",
        notes="Seats are shots, titles, sound, effects, precision and check. An AI app joins one and then edits with by=SEAT. "
        "A person can pause and stop every seat, and nobody can save while paused. Nothing here is part of the project",
    ),
    _c(
        "MEMORY",
        "MEMORY show [KEY] | set KEY VALUE | add KEY [NAME] VALUE | remove KEY [VALUE] | approve CLIP... [AS NAME] | reject KIND VALUE [WHY TEXT] | check | export FILE.json | load FILE.json | clear",
        "What this project remembers: fonts, colours, approvals, rejections",
        'MEMORY reject effect glitch WHY "too noisy"',
        since="0.5",
        notes="Stored in this project only. MEMORY set workflow fast for previews only on request, guided for review. A/B always requires a user request",
    ),
    _c(
        "CHECK",
        "CHECK [FILE | fix | --versions]",
        "Measure the timeline or an export against the brief",
        "CHECK",
        False,
        "0.4",
        notes="fix corrects size, loudness and safe quality defects, and only keeps "
        "changes that meet more goals. --versions compares every snapshot",
    ),
    _c(
        "HELP",
        "HELP [COMMAND | PROPERTY | commands | properties | enums | nodes]",
        "This catalogue",
        "HELP TEXT add",
        False,
        "0.3",
    ),
    _c(
        "WATCH",
        "WATCH [FILM|timeline] [T T] [--pages N] [--full] [--speech|--no-speech] | FILM VS OTHER",
        "A whole film at once, as a report and pictures",
        "WATCH timeline",
        False,
        since="0.9",
        notes="FILM is an asset, a file in out/ or timeline. The report names shots, zooms, whips, shakes, flashes, freezes, "
        "how cuts lie on hits and beats, faults and the strongest moments. Open every picture under pictures, score first. "
        "T T shows a short stretch picture by picture. VS sets a film beside a reference. A film of over 3,600 pictures is "
        "measured with every second or third one unless --full is given. See docs/WATCH.md",
    ),
    _c(
        "READ",
        "READ [FILM|timeline] [T T] [--pages N] [--large] [--speech] | [FILM] [T T] AFTER [FILM] [T T] | FILM FRAME NUMBER | done",
        "See a film before and after an edit: 50 pictures per 5 seconds, exact frames",
        "READ raw 0 5",
        False,
        since="0.9",
        notes="Read the footage before you edit, and plan by frame number. Open every image under pictures. After the edit READ timeline 0 5 "
        "AFTER raw 0 5 lays the result out in the same places, outlines what changed and lists what is new, gone or wrong. AFTER without a "
        "name compares with the reading of the same place before the edit. FRAME shows one frame in full size. READ done, alone, deletes the "
        "pictures of READ and WATCH: only when the person says that the editing is completed. See docs/READ.md",
    ),
    _c(
        "AB",
        "AB find [SECONDS] | make [T T] [ABOUT feel|camera|colour] | make [T T] JSON | show | choose A|B|mix [PART=A|B ...] | rest [CLIP...]",
        "Only on user request, compare two versions and record the choice",
        "AB make",
        since="0.9",
        notes="make shows A and then B in one small film with sound and changes nothing in the project. JSON holds your own two versions: "
        "{about, A:{name, does:{PART:[COMMANDS]}}, B:{...}}, where {clip}, {sound}, {hit}, {hits}, {start} and {end} are filled in. "
        "Parts are time, cuts, camera, shake, colour, words and sound. choose B sound=A mixes, applies it, and writes it into MEMORY. rest "
        "uses the chosen commands on the other clips as a beginning. See docs/PREVIEW.md",
    ),
    _c("FRAME", "FRAME T FILE.png", "Save one frame", "FRAME f:12 check.png", False),
    _c(
        "SHEET",
        "SHEET T T FILE.png [--motion|--detail]",
        "Eight frames in one picture. --detail shows every frame with a ruler of 0.01 s",
        "SHEET 0 2s strip.png",
        False,
    ),
    _c(
        "PREVIEW",
        "PREVIEW film [T T] | good | clip T T [--source ASSET] [--silent] [--proxies] [WxH] [Nfps]",
        "Render a review clip",
        "PREVIEW film",
        False,
        notes="film makes the whole film small, with sound, at up to 30 frames a second: cuts, lengths and sound are those of the export, and "
        "simpler names what is drawn more simply. Unchanged parts are used again. Show the file to the person, change what they say, "
        "and make another one. good notes that the person likes this version. EXPORT warns when nobody has said so. See docs/PREVIEW.md",
    ),
    _c(
        "TRANSCRIPT",
        "TRANSCRIPT list CLIP | select CLIP ID... | hear CUT_NUMBER ACTION CLIP ARGS... | delete CLIP FIRST [LAST] | sentence CLIP N | fillers CLIP [WORDS...] | pauses CLIP SECONDS [KEEP]",
        "List speech or ripple every track at word boundaries",
        "TRANSCRIPT list voice",
        True,
    ),
    _c(
        "JOB",
        "JOB list | status ID | cancel ID | retry ID",
        "Inspect or recover background jobs",
        "JOB list",
        False,
    ),
    _c(
        "EXPORT",
        "EXPORT FILE [WxH|720p|1080p|4K] [Nfps] [H264|H265|AV1|VP9|PRORES] [HIGH] [CRF N] [BITRATE R] [HW] [PARTS SECONDS] [BEST]",
        "Deliver video, audio, GIF or timeline interchange (.otio .edl)",
        "EXPORT final.mp4 1080p HIGH",
        False,
        notes="PARTS 5s makes parts of about 5 seconds, one after the other, and joins them without encoding them again. "
        "Parts that have not changed since the last time are used again, and after a crash the same command goes on where it "
        "stopped. Use it only when the person asks for it. The sound is made once for the whole film. "
        "BEST, also only when the person asks for it: every different picture goes once through the anime upscaler Real-ESRGAN and RIFE "
        "makes the pictures in between, 60 a second unless Nfps is given. It needs both programs on the computer and takes about 3 s "
        "for each different picture on a laptop, so say the time first",
    ),
    _c(
        "MINI",
        "MINI on [140p|240p|320p|360p] [EVERY 4m|90s|step] | off | now | open [WIDTH] | notes | status",
        "Live mini preview window",
        "MINI on 240p EVERY 4m",
        False,
        since="0.9",
        notes="Only when the person asks for it. A separate low-priority process draws the whole film small after a step "
        "that changed it, at most every EVERY (default 4m, or after every step), so you never wait. MINI open shows the "
        "page /mini.html as a small window: the preview, your last step, the cuts and measured advice. The person can "
        "send notes and drag a cut there; your next command carries them as a warning with the code person_note. Read "
        "and follow them. The final export is not affected",
    ),
    _c(
        "PARTS",
        'PARTS start ["FILE"] [SECONDS] [options of EXPORT] | ready T|all | show | finish | stop | clear',
        "Export done parts while editing goes on, on request",
        'PARTS start "film.mp4" 5s',
        False,
        since="0.8",
        notes="For slow computers. The person says for example: export in 5 second parts. Then PARTS start, edit from front to back, "
        "say PARTS ready 5s when everything up to 5 s is finished, go on with the next seconds while that part is exported, and end "
        "with PARTS finish, which exports what is missing, makes the sound and joins everything. Without PARTS ready a part counts as "
        "finished when it has not changed for 12 seconds. A part that is changed later is simply made again. show tells the state of each part",
    ),
]
VERBS = sorted({c["command"].split()[0].lower() for c in COMMANDS})


def enums():
    from engine.model import CURVES, FORMS, RAMPS
    from engine.nodes import JOINS
    from engine.registry import nodes
    from engine.render import ANIMS
    from engine import fx
    from engine.visual import BLENDS, COLORS, EFFECTS, SHAPES

    return dict(
        blend=BLENDS,
        shape=SHAPES + ["bezier"],
        effect=EFFECTS,
        fx=sorted(fx.ALL),
        transition=ANIMS,
        join=JOINS,
        hsl_channel=list(COLORS),
        speed_preset=list(RAMPS),
        easing="linear hold ease-in ease-out ease-in-out".split() + [*FORMS, *CURVES, "bezier(x1,y1,x2,y2)"],
        curve_preset=CURVES,
        track_type="video overlay text audio effect adjustment graphic".split(),
        text_style=PROPERTIES["style"]["choices"],
        node=sorted(nodes()),
    )


def availability():
    """What this machine can do now. Nothing here is assumed."""
    import cv2
    import os
    from perception.subject import model_path
    from perception.vision import home

    models = {
        k: model_path(k) is not None
        for k in ("u2netp.onnx", "rife49.onnx", "yolox.onnx", "tiny")
    }
    return dict(
        cutout=models["u2netp.onnx"],
        neural_interpolation=models["rife49.onnx"],
        object_detection=models["yolox.onnx"],
        offline_transcription=models["tiny"],
        find_by_description=home() is not None,
        opencl_compositing=bool(cv2.ocl.useOpenCL()),
        hardware_encoding="probed when EXPORT ... HW runs",
        cpu_threads=os.cpu_count(),
    )


def describe(topic=None):
    """Compact by default. Ask for one command or property for its full record."""
    full = {**PROPERTIES}
    lists = enums()
    for name, key in dict(
        blend="blend", mask="shape", anim_in="transition", anim_out="transition"
    ).items():
        full[name] = {**full[name], "choices": lists[key]}
    if not topic:
        groups = {}
        for k, v in full.items():
            groups.setdefault(v["group"], []).append(k)
        return dict(
            version=VERSION,
            protocol=PROTOCOL,
            time_format=T,
            commands={c["command"]: c["summary"].split(". ")[0] for c in COMMANDS},
            properties=groups,
            more="HELP COMMAND, HELP PROPERTY, HELP commands, HELP properties, HELP enums, HELP nodes",
            available=availability(),
        )
    key = topic.strip().lower()
    if key == "commands":
        return dict(commands=COMMANDS)
    if key == "properties":
        return dict(properties=full)
    if key == "enums":
        return lists
    if key == "nodes":
        from engine.registry import nodes

        return {k: dict(summary=n.summary, params=n.params) for k, n in nodes().items()}
    rows = [c for c in COMMANDS if c["command"].lower() == key] or [
        c for c in COMMANDS if c["command"].split()[0].lower() == key
    ]
    found = {}
    if rows:
        found["commands"] = rows
    if key in full:
        found["property"] = {key: full[key]}
    if found:
        return found
    names = [c["command"].lower() for c in COMMANDS] + VERBS + list(full)
    raise EditError(
        f"No help for '{topic}'", "unknown_topic", suggestions=closest(key, names)
    )


class EditError(ValueError):
    """An error with a stable code and usable recovery information."""

    def __init__(self, message, code="invalid", hint=None, suggestions=()):
        super().__init__(message)
        self.code, self.hint, self.suggestions = code, hint, list(suggestions)


def closest(word, names):
    return difflib.get_close_matches(
        str(word), list(dict.fromkeys(map(str, names))), 3, 0.55
    )


def check_values(p, ids):
    """Reject values that would break or stall rendering. Warn about unusual ones."""
    warnings = []
    for k in ids:
        c = p["clips"].get(k)
        if not c:
            continue
        if c.get("cover"):
            grown = [c.get("scale", 1), *(e[1] for e in c["keys"].get("scale", []))]
            room = max(0, (min(map(abs, grown)) - 1) / 2) + 1e-3
            moved = [
                v
                for f in "xy"
                for v in (
                    [e[1] for e in c["keys"][f]] if f in c["keys"] else [c.get(f, 0.5)]
                )
            ]
            if max(abs(v - 0.5) for v in moved) > room:
                warnings.append(
                    dict(
                        code="cover_gap",
                        id=k,
                        message="COVER crops to the canvas before moving, so this "
                        "position shows empty bars. To pan, turn COVER off and use "
                        "SCALE, or use REFRAME to follow a subject",
                    )
                )
        for name, spec in PROPERTIES.items():
            values = [c[name]] if name in c else []
            values += [e[1] for e in c["keys"].get(name, [])]
            for v in values:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                if "limits" in spec:
                    lo, hi = spec["limits"]
                    if not lo <= v <= hi:
                        raise EditError(
                            f"{k}.{name}={v:g} is outside {lo}..{hi}",
                            "out_of_range",
                            f"Use a value within {lo}..{hi} {spec.get('unit', '')}".strip(),
                        )
                lo, hi = spec.get("recommended_range", (None, None))
                if (lo is not None and v < lo) or (hi is not None and v > hi):
                    warnings.append(
                        dict(
                            code="unusual_value",
                            id=k,
                            property=name,
                            value=v,
                            message=f"{k}.{name}={v:g} is outside the usual {lo}..{hi}",
                        )
                    )
                    break
        duck = c.get("duck")
        if duck and duck[0] not in p["clips"]:
            warnings.append(
                dict(
                    code="missing_sidechain",
                    id=k,
                    message=f"{k} ducks under '{duck[0]}', which no longer exists",
                )
            )
    return warnings

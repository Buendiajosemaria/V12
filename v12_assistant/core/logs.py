"""The V12 log: a text block in the .blend file that every request, routing
decision and result is written to.
"""

import time

import bpy


LOG_NAME = "V12 Log"


def log(line):
    txt = bpy.data.texts.get(LOG_NAME) or bpy.data.texts.new(LOG_NAME)
    txt.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")

#!/usr/bin/bash

# kill all screen sessions
screen -ls | grep -o '[0-9]*\.' | sed 's/\.$//' | xargs -I {} screen -S {} -X quit

# delete sweep id
rm -f sweep.data
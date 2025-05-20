#!/bin/bash

# Find all Makefiles recursively and execute 'make setup' in their directories
find . -type f -name "Makefile" -execdir sh -c 'echo "Running make setup in $(pwd)" && make setup' \;
#!/bin/bash
set -e

echo "Sorting imports with isort..."
isort src test setup.py

echo "Formatting with black..."
black src test setup.py

echo "Linting with flake8..."
flake8 src test setup.py

#!/usr/bin/env bash
cd "$HOME/sign-language-to-speech" || exit 1
if [ -x "$HOME/sign-language-to-speech/.venv/bin/streamlit" ]; then
  exec "$HOME/sign-language-to-speech/.venv/bin/streamlit" run app.py --server.headless false
fi
exec python3 -m streamlit run app.py --server.headless false

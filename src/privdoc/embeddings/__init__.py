"""Embedding providers.

A provider turns text into fixed-size numerical vectors. The default and only
ship-included provider talks to a **local** Ollama server, so no text ever leaves
your machine. The interface is deliberately tiny so remote providers (OpenAI,
Hugging Face, etc.) can be plugged in behind the same protocol.
"""

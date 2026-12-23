# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Shared DashScope selector, model list, retry delays and input prompts."""
import http.client
import json


MODELS = ('alibaba-cn/qwen4-35b-a3b', 'alibaba-cn/deepseek-v4.1-flash-1214',
          'alibaba-cn/deepseek-v4.1-flash-1017', 'alibaba-cn/qwen3.6-flash',
          'alibaba-cn/qwen3.8-flash')
RETRY_DELAYS = (2, 4)


def token_count(value):
    """Return a valid token count or None."""
    return value if type(value) is int and value >= 0 else None


def complete(model, key, public):
    """Make one selection request and return content, token counts, and HTTP status."""
    connection = None
    status = None
    try:
        query, cards = public
        body = json.dumps({
            'model': model[len('alibaba-cn/'):],
            'messages': [
                {'role': 'system', 'content': 'Select the applicable tool for the request. Return only its ID, or NONE if no tool applies.'},
                {'role': 'user', 'content': json.dumps({'query': query, 'candidates': cards}, ensure_ascii=True)},
            ],
        }).encode('utf-8')
        connection = http.client.HTTPSConnection('dashscope.aliyuncs.com', timeout=60)
        connection.request('POST', '/compatible-mode/v1/chat/completions', body=body,
                           headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        response = connection.getresponse()
        status = response.status
        if status != 200:
            return None, None, None, None, status
        data = json.loads(response.read().decode('utf-8'))
        content = data['choices'][0]['message']['content']
        if not isinstance(content, str):
            content = ''
        usage = data.get('usage')
        if not isinstance(usage, dict):
            usage = {}
        details = usage.get('completion_tokens_details')
        if not isinstance(details, dict):
            details = {}
        return (content, token_count(usage.get('prompt_tokens')),
                token_count(usage.get('completion_tokens')),
                token_count(details.get('reasoning_tokens')), status)
    except Exception:
        # Do not print exception text, response bodies, or request headers.
        return None, None, None, None, None
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass


def read_key():
    """Read one API key from standard input without storing it."""
    try:
        key = input('DashScope Beijing API key: ').strip()
    except (EOFError, OSError, KeyboardInterrupt):
        raise SystemExit('API key input cancelled.') from None
    if not key:
        raise SystemExit('No API key provided.')
    if not key.isascii() or any(ch.isspace() for ch in key):
        raise SystemExit('Missing or invalid DASHSCOPE_API_KEY')
    return key


def read_start(total):
    """Read the included one-based first request for this run or chunk."""
    text = input('Start from request (1-{}): '.format(total)).strip()
    try:
        first = int(text)
    except ValueError:
        raise SystemExit('Expected an integer start request.') from None
    if not 1 <= first <= total:
        raise SystemExit('Start request must be between 1 and {}.'.format(total))
    return first

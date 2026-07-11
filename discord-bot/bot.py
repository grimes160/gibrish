import asyncio
import os
import re

import discord
import requests
from aiohttp import web

N8N_WEBHOOK = os.environ["N8N_WEBHOOK_URL"]
BOT_TOKEN   = os.environ["DISCORD_BOT_TOKEN"]
ISH_URL     = os.environ.get("ISH_URL", "http://ish:8200")
ISH_TOKEN   = os.environ.get("ISH_TOKEN", "")

# v0.6 proactive path: gibr-tools pushes finished alert triages to /notify on
# this port (docker network only — never published in compose) and the bot
# posts them to the alerts channel. Posting must happen HERE, in the bot
# process: approval reactions are keyed on the bot's own message ids.
NOTIFY_PORT      = int(os.environ.get("NOTIFY_PORT", "8300"))
NOTIFY_TOKEN     = os.environ.get("NOTIFY_TOKEN", ISH_TOKEN)
ALERT_CHANNEL_ID = int(os.environ.get("ALERT_CHANNEL_ID") or "0")  # 0 = disabled


class GibrClient(discord.Client):
    async def setup_hook(self):
        # aiohttp rides the bot's own event loop, so /notify handlers can
        # await channel.send directly
        app = web.Application()
        app.router.add_post("/notify", handle_notify)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", NOTIFY_PORT).start()
        print(f"Notify endpoint listening on :{NOTIFY_PORT}")


intents = discord.Intents.default()
intents.message_content = True
intents.guild_messages = True
client = GibrClient(intents=intents)

# v0.4 approval round-trip: gibr-tools appends [ISH-APPROVAL:<request_id>]
# markers when a discord-gated action is queued. The bot strips them, posts
# the reply with ✅/❌ reactions, and an admin's reaction drives POST /approve.
# Approval authority = guild administrator, checked per reaction — never the
# model, never an env list that can drift.
APPROVAL_RE = re.compile(r"\[ISH-APPROVAL:([0-9a-fA-F-]{8,})\]")
APPROVE_EMOJI = "✅"   # ✅
DENY_EMOJI    = "❌"   # ❌
pending_approvals: dict[int, list[str]] = {}  # message.id -> request_ids

@client.event
async def on_ready():
    print(f"Logged in as {client.user}")
    print(f"Webhook target: {N8N_WEBHOOK}")

@client.event
async def on_message(message):
    if message.author.bot:
        return

    if message.content.strip().startswith("!curator"):
        await trigger_curator(message)
        return

    if client.user not in message.mentions:
        return

    print(f"Mention from {message.author}: {message.content[:80]}")
    payload = {
        "content":    message.content,
        "channel_id": str(message.channel.id),
        "author":     str(message.author.display_name)
    }
    try:
        # off the event loop — a slow mention round-trip must not delay
        # reaction handling or alert posting
        resp = await asyncio.to_thread(
            requests.post, N8N_WEBHOOK, json=payload, timeout=60
        )
        if resp.status_code == 200 and resp.text.strip():
            data = resp.json()
            reply = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if reply:
                await send_reply(message.channel, reply)
        else:
            print(f"Unexpected response: {resp.status_code} — {resp.text[:200]}")
    except Exception as e:
        print(f"Error: {e}")


async def send_reply(channel, reply):
    """Post a reply; if it carries approval markers, arm the reactions."""
    request_ids = APPROVAL_RE.findall(reply)
    # truncate AFTER extracting/stripping markers — a naive cap on the raw
    # reply could sever a trailing marker and silently disarm the approval
    text = APPROVAL_RE.sub("", reply).strip()[:1900]
    sent = await channel.send(text or "(queued an action for approval)")
    if request_ids:
        pending_approvals[sent.id] = request_ids
        await sent.add_reaction(APPROVE_EMOJI)
        await sent.add_reaction(DENY_EMOJI)


async def handle_notify(request):
    """Internal endpoint for gibr-tools' alert triage (v0.6). Token-checked
    even though the port is never published — defense in depth costs a header."""
    if not NOTIFY_TOKEN or request.headers.get("X-Notify-Token", "") != NOTIFY_TOKEN:
        return web.json_response({"error": "invalid token"}, status=401)
    if not ALERT_CHANNEL_ID:
        return web.json_response({"error": "ALERT_CHANNEL_ID not configured"}, status=503)
    body = await request.json()
    content = (body.get("content") or "").strip()
    if not content:
        return web.json_response({"error": "empty content"}, status=400)
    channel = client.get_channel(ALERT_CHANNEL_ID) or await client.fetch_channel(
        ALERT_CHANNEL_ID
    )
    await send_reply(channel, content)
    return web.json_response({"status": "posted"})


@client.event
async def on_raw_reaction_add(payload):
    if payload.message_id not in pending_approvals:
        return
    if payload.member is None or payload.member.bot:
        return
    emoji = str(payload.emoji)
    if emoji not in (APPROVE_EMOJI, DENY_EMOJI):
        return
    if not payload.member.guild_permissions.administrator:
        print(f"Ignored approval reaction from non-admin {payload.member}")
        return

    request_ids = pending_approvals.pop(payload.message_id)
    decision = "approve" if emoji == APPROVE_EMOJI else "deny"
    channel = client.get_channel(payload.channel_id)
    for rid in request_ids:
        try:
            resp = requests.post(
                f"{ISH_URL}/approve",
                json={"request_id": rid, "decision": decision,
                      "approver": str(payload.member)},
                headers={"x-ish-token": ISH_TOKEN},
                timeout=30,
            )
        except Exception as e:
            await channel.send(f"Failed to reach ISH for approval: {e}")
            continue
        if resp.status_code == 404:
            await channel.send("That approval expired — ask again.")
        elif resp.status_code != 200:
            await channel.send(f"ISH approval failed: HTTP {resp.status_code}")
            print(f"ISH /approve error: {resp.status_code} — {resp.text[:200]}")
        else:
            result = resp.json()
            if result.get("status") == "denied":
                await channel.send(f"Denied — `{result.get('action')}` will not run.")
            elif result.get("status") == "completed":
                await channel.send(
                    f"Approved by {payload.member.display_name} — "
                    f"`{result.get('action')}` ran on {result.get('host')} "
                    f"(exit {result.get('exit_code')})."
                )
            else:
                await channel.send(
                    f"`{result.get('action')}`: {result.get('status')} — "
                    f"{(result.get('stderr') or '')[:200]}"
                )


async def trigger_curator(message):
    payload = {
        "action": "run_curator",
        "params": {"service": "jobspy-curator-bebop.service"}
    }
    headers = {"x-ish-token": ISH_TOKEN}
    try:
        resp = requests.post(f"{ISH_URL}/execute", json=payload, headers=headers, timeout=15)
        if resp.status_code != 200:
            await message.channel.send(f"Failed to start curator: HTTP {resp.status_code}")
            print(f"ISH error: {resp.status_code} — {resp.text[:200]}")
            return
        result = resp.json()
        if result.get("status") == "pending-approval":
            # run_curator is discord-gated since v0.4 — same reaction flow
            window = int(result.get("expires_in", 0))
            await send_reply(
                message.channel,
                f"Curator run queued — an admin must approve within {window}s. "
                f"[ISH-APPROVAL:{result['request_id']}]",
            )
        elif result.get("status") == "completed":
            await message.channel.send("Curator started on Bebop.")
        else:
            await message.channel.send(
                f"Curator request: {result.get('status')} — "
                f"{(result.get('stderr') or '')[:200]}"
            )
    except Exception as e:
        await message.channel.send(f"Failed to reach ISH: {e}")
        print(f"ISH exception: {e}")


if __name__ == "__main__":
    client.run(BOT_TOKEN)

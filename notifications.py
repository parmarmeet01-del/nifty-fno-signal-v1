import requests

def send_telegram(bot_token: str, chat_id: str, message: str):
    """Send one user-requested Telegram alert. Returns (success, detail)."""
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        response = requests.post(
            url,
            data={"chat_id": chat_id, "text": message},
            timeout=15
        )
        payload = response.json()
        if response.ok and payload.get("ok"):
            return True, "sent"
        return False, payload.get("description", response.text[:300])
    except Exception as exc:
        return False, str(exc)

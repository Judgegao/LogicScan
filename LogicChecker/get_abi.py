from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import urllib3
import requests
import time
import logging
import os
import fcntl
import hashlib
import tempfile
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

# Etherscan limits calls per second per API key; stay below it across all processes on this machine.
# Set ETHERSCAN_CALLS_PER_SECOND to the key's limit minus a margin (the batch extractor sets it per key).
ETHERSCAN_CALLS_PER_SECOND = float(os.environ.get("ETHERSCAN_CALLS_PER_SECOND", "4"))


def wait_for_etherscan_slot(api_key=""):
    """Block until this process may call Etherscan with api_key; calls sharing a key are spaced evenly."""
    tag = hashlib.sha1(str(api_key).encode()).hexdigest()[:8]
    with open(os.path.join(tempfile.gettempdir(), f"logicscan_etherscan_rate_{tag}"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # released when the file closes
        f.seek(0)
        try:
            last = float(f.read() or 0)
        except ValueError:
            last = 0.0
        now = time.time()
        slot = max(now, last + 1 / ETHERSCAN_CALLS_PER_SECOND)
        if slot > now:
            time.sleep(slot - now)
        f.seek(0)
        f.truncate()
        f.write(repr(slot))


def throttle_urllib_etherscan():
    """crytic-compile downloads sources with urllib; route its Etherscan calls through the same limiter."""
    if getattr(urllib.request.urlopen, "_etherscan_throttled", False):
        return
    original = urllib.request.urlopen

    def urlopen(url, *args, **kwargs):
        target = url if isinstance(url, str) else getattr(url, "full_url", "")
        if "etherscan.io" in target:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(target).query)
            wait_for_etherscan_slot(query.get("apikey", [""])[0])
        return original(url, *args, **kwargs)

    urlopen._etherscan_throttled = True
    urllib.request.urlopen = urlopen


LEGACY_EXPLORER_API_URLS = {
    43114: "https://api.snowtrace.io/api",
}


def _has_unusable_abi(data: dict) -> bool:
    result = data.get("result")
    if not isinstance(result, list) or not result:
        return False
    abi = result[0].get("ABI")
    return isinstance(abi, str) and not abi.strip().startswith("[")


def get_contract_source_code(etherscan_api_key, contract_address, chainid,etherscan_api_url = "https://api.etherscan.io/v2/api"):    
    # Configure the retry strategy.
    session = requests.Session()
    retry_strategy = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    params = {
        "chainid": chainid,
        "module": "contract",
        "action": "getsourcecode",
        "address": contract_address,
        "apikey": etherscan_api_key
    }
    
    wait_for_etherscan_slot(etherscan_api_key)
    
    try:
        # Decide whether to verify SSL based on the environment variable.
        verify_ssl = os.environ.get('VERIFY_SSL', 'true').lower() == 'true'
        
        # Disable urllib3 SSL warnings when verification is disabled.
        if not verify_ssl:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        response = session.get(
            etherscan_api_url, 
            params=params, 
            verify=verify_ssl,  # Control SSL verification via environment variable.
            timeout=30
        )
        response.raise_for_status()  # Check for HTTP errors.
        data = response.json()
        fallback_url = LEGACY_EXPLORER_API_URLS.get(int(chainid)) if chainid is not None else None
        if (
            fallback_url
            and (data.get("status") != "1" or _has_unusable_abi(data))
        ):
            legacy_params = dict(params)
            legacy_params.pop("chainid", None)
            legacy_response = session.get(
                fallback_url,
                params=legacy_params,
                verify=verify_ssl,
                timeout=30,
            )
            legacy_response.raise_for_status()
            return legacy_response.json()

        return data
    except requests.exceptions.RequestException as e:
        logger.error(f"请求错误 ({contract_address}): {e}")
        # Return error details without interrupting the program.
        return {"status": "0", "message": f"Error: {str(e)}", "result": []}

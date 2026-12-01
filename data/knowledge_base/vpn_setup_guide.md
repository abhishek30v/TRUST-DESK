# VPN Setup and Troubleshooting Guide (IT-NET-014)

The corporate VPN client is GlobalProtect. VPN is required to reach internal systems (intranet, HR portal, file shares, internal Git) when working outside the office.

## First-time setup (Windows and macOS)
1. Install "GlobalProtect" from the Company Portal / Software Center. Do not download it from the internet.
2. Open GlobalProtect and enter the portal address: vpn.corp.example
3. Sign in with your corporate email and password.
4. Approve the MFA push notification in the Authenticator app.
5. The icon turns into a shield with a check mark when connected.

## Common problems and fixes
- "Portal unreachable": check your home internet works, then try the backup portal vpn2.corp.example.
- "Authentication failed": your password may have expired or your account is locked. Reset it in the Self-Service Password Portal, then wait 10 minutes before reconnecting.
- Connected but internal sites do not load: disconnect, run `ipconfig /flushdns` (Windows) or `sudo dscacheutil -flushcache` (macOS), then reconnect.
- VPN disconnects every few minutes: switch from Wi-Fi 2.4 GHz to 5 GHz or a wired connection, and make sure the laptop is not set to sleep the network adapter.
- MFA push never arrives: open the Authenticator app manually and pull down to refresh; if it still fails, use the 6-digit code option.

## Rules
- Split tunnelling is disabled: all traffic goes through the VPN while connected.
- VPN sessions disconnect automatically after 12 hours.
- Using personal or third-party VPN services on company devices is not allowed.

If none of the steps work, raise a ticket in the IT Service Portal under category "Network > VPN" and attach a screenshot of the error.

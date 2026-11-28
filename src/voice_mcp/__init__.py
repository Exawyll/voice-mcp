"""Serveur MCP vocal et CLI de test pour parler aux agents de code."""

__version__ = "0.1.0"

_ssl_configured = False


def configure_ssl() -> None:
    """Injecte le magasin de certificats natif macOS dans `ssl` avant tout import réseau."""
    global _ssl_configured
    if _ssl_configured:
        return
    import truststore

    truststore.inject_into_ssl()
    _ssl_configured = True


configure_ssl()

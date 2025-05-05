class Connection():
    def __init__(self, name: str, connection_type: str, endpoint: str, api_key: str, deployment: str, api_version: str):
        self.name = name
        self.connection_type = connection_type
        self.endpoint = endpoint
        self.api_key = api_key
        self.deployment = deployment
        self.api_version = api_version

def pytest_configure(config):
    config.addinivalue_line("markers", "slow: end-to-end checks that take a few minutes on CPU")

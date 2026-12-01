def pytest_addoption(parser):
    parser.addoption('--robotwin', action='store_true', default=False,
                     help='run native RoboTwin integration checks using the configured environment')

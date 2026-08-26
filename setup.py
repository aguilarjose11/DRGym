from setuptools import setup, find_packages

setup(
    name="risk_aware_grid",
    version="1.0.0",
    description="DR-Gym: A Gymnasium Environment for Demand Response in Electricity Markets",
    author="Anonymous",
    author_email="",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "gymnasium>=0.28.1",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
        ],
        # sb3-contrib's version tracks stable-baselines3's release numbering
        # 1:1 — keep these two bounds identical.
        "rl": [
            "stable-baselines3>=2.1.0,<2.4.0",
            "sb3-contrib>=2.1.0,<2.4.0",
        ],
        # CityLearn is optional (BuildingSimulator falls back to a synthetic
        # demand profile if it's unavailable — see CLAUDE.md). It's kept out of
        # install_requires deliberately: CityLearn's own dependency list
        # includes an unpinned `torch`/`torchvision`, so a plain
        # `pip install CityLearn` (transitively, via this extra) will silently
        # reinstall a fresh torch from PyPI in-place, overwriting a
        # deliberately version-pinned conda pytorch install (GPU users in
        # particular: see environment.yml). Prefer:
        #   pip install --no-deps "CityLearn>=2.1.0"
        #   pip install doe-xstock NREL-PySAM openstudio scikit-learn simplejson
        "citylearn": [
            "CityLearn>=2.1.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)

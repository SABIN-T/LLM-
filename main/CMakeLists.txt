# Note: Leaving REQUIRES unspecified on ESP-IDF's `main` component automatically links
# all local components (hdc_memory) and managed components (joltwallet/littlefs) across IDF v4/v5.
idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
)


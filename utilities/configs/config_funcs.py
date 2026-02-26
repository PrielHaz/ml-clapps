import configparser
import os


def get_config_value(group_name, var_name, config_file_name="config.ini"):
    """
    Retrieves the value for a given variable under a specified group in the config.ini file.

    :param group_name: The name of the group in the config.ini file.
    :param var_name: The name of the variable within the group.
    :return: The value of the specified variable.
    :raises: Exception if the group name or variable name does not exist.
    """
    config = configparser.ConfigParser(
        interpolation=configparser.ExtendedInterpolation()
    )
    this_file_path = os.path.dirname(os.path.abspath(__file__))
    config.read(os.path.join(this_file_path, config_file_name))

    if group_name not in config:
        raise Exception(f"Group '{group_name}' not found in configuration.")
    if var_name not in config[group_name]:
        raise Exception(f"Variable '{var_name}' not found in group '{group_name}'.")

    return config[group_name][var_name]


if __name__ == "__main__":
    # Example usage
    try:
        value = get_config_value("my_group", "my_variable")
        print(value)
    except Exception as e:
        print(e)

    value = get_config_value("MimicDataset", "pngs_path")
    print(value)

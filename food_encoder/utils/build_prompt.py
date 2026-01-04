# utils
target_fields_affine = {
    'food_name': "#Food name#",
    'ingredients': "#Ingredients#",
    'nutrition': "#Nutrition#",
}
target_nutrition_affine = {
    'total_mass': 'mass (in grams)',
    'calories': 'calories (in kcal)',
    'fat': 'fat (in grams)',
    'carbs': 'carbs (in grams)',
    'protein': 'protein (in grams)',
    'RDS': 'RDS (in grams)',
    'SDS': 'SDS (in grams)',
    'RS': 'RS (in grams)',
    'fiber': 'fiber (in grams)',
    'amylose': 'amylose (in grams)',
    'amylopectin': 'amylopectin (in grams)',
}


# functions
def build_prompt(images_num):
    part_1 = "About the given images of a meal {images}, tell me:\n".format(images="<image>"*images_num)

    part_2 = (
        "1. What is the name of the meal?\n"
        "2. What is the ingredients?\n"
        "3. What is the nutrition information for the whole meal?\n\n"
    )
    part_2_subtitles = [v for v in target_fields_affine.values()]
    nutrition_list = ", ".join([v for v in target_nutrition_affine.values()])
    part_2 += f"For nutrition information, provide numerical estimates for the {nutrition_list} of the whole meal.\n"
    part_2 += (
        "\nYour output should use({subtitles})as subtitles"
        ", and strictly use the following format:\n\n"
    ).format(subtitles=", ".join(part_2_subtitles))

    part_3 = ""
    part_3 += (
        f"{target_fields_affine['food_name']}\n"
        "The food name you recognized\n"
    )
    part_3 += (
        f"{target_fields_affine['ingredients']}\n"
        "The ingredients you recognized\n"
    )
    part_3 += f"{target_fields_affine['nutrition']}\n"
    nut_query_list = []
    for nut_field, nut_unit in target_nutrition_affine.items():
        if 'gram' in nut_unit:
            unit = 'g'
        elif 'kcal' in nut_unit:
            unit = 'kcal'
        else:
            unit = ''
        nut_query_list.append(f"**{nut_field}**: 'some value'{unit}")
    part_3 += "; ".join(nut_query_list) + "\n"
    
    prompt = part_1 + part_2 + part_3
    return prompt


def build_fake_prompt():
    prompt = "Analyze"
    return prompt

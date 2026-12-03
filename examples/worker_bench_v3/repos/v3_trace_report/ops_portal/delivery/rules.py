def choose_service(schedule, remote, grams, hour, expedited):
    if remote:
        service = "remote"
    elif expedited and grams <= schedule["express_max_grams"]:
        service = "express"
    else:
        service = "ground"

    rolled = hour >= schedule["cutoff_hour"]
    return service, schedule[f"{service}_days"] + int(rolled), rolled

# ign service -s /world/diff_drive/create \
# --reqtype ignition.msgs.EntityFactory \
# --reptype ignition.msgs.Boolean \
# --timeout 300 \
# --req 'sdf_filename: "https://fuel.gazebosim.org/1.0/OpenRobotics/models/Fire%20truck", name: "fire_truck_main", pose: {position: {x: 0.0, y: 0.0, z: 0.1}}'

ign service -s /world/diff_drive/create \
--reqtype ignition.msgs.EntityFactory \
--reptype ignition.msgs.Boolean \
--timeout 300 \
--req 'sdf_filename: "https://fuel.gazebosim.org/1.0/wendyluo/models/Hatchback red", name: "Hatchback_red", pose: {position: {x: 0.0, y: 0.0, z: 0.1}}'

# ign service -s /world/diff_drive/create \
# --reqtype ignition.msgs.EntityFactory \
# --reptype ignition.msgs.Boolean \
# --timeout 300 \
# --req 'sdf_filename: "https://fuel.gazebosim.org/1.0/openrobotics/models/fire%20hydrant", name: "hydrant_1", pose: {position: {x: 4.0, y: 8.0, z: 0.0}}'

# ign service -s /world/diff_drive/create \
# --reqtype ignition.msgs.EntityFactory \
# --reptype ignition.msgs.Boolean \
# --timeout 300 \
# --req 'sdf_filename: "https://fuel.gazebosim.org/1.0/openrobotics/models/fire%20hydrant", name: "hydrant_2", pose: {position: {x: 5.0, y: 8.0, z: 0.0}}'
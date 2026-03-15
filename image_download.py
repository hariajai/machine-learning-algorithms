from simple_image_download import simple_image_download as simp

def download_images(keyword, limit):
    response = simp.simple_image_download
    response().download(keyword, limit)

# Specify the keyword and number of images to download
keyword = 'tree limbs without power lines'  # Example keyword
limit = 10  # Example limit

download_images(keyword, limit)
